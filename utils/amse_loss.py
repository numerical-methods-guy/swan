"""AMSE (Adjusted Mean Squared Error) loss function implementation.

Reference: "Fixing the Double Penalty in Data-Driven Weather Forecasting
Through a Modified Spherical Harmonic Loss Function" (Subich et al., 2025)
"""

import torch
import torch_harmonics as harmonics
import logging
from torch.cuda.amp import autocast


class AMSELoss(torch.nn.Module):
    """Adjusted Mean Squared Error loss using spherical harmonic decomposition.

    Separates amplitude errors from decorrelation errors to avoid smoothing bias.
    Handles complex coefficients from SHT properly.
    """

    def __init__(
        self,
        nlat,
        nlon,
        grid="equiangular",
        norm="backward",
    ):
        """Initialize AMSE loss with spherical harmonic transform.

        Args:
            nlat: Number of latitude points
            nlon: Number of longitude points
            grid: Grid type (see Torch Harmonic documentation)
            norm: Normalization for SHT ('backward', 'forward', or 'ortho'; see Torch Harmonic documentation)
        """
        super().__init__()

        # Initialize spherical harmonic transform
        self.sht = harmonics.RealSHT(nlat=nlat, nlon=nlon, grid=grid, norm=norm)

        # Store dimensions and numerical stability parameters
        self.nlat = nlat
        self.nlon = nlon

    def _compute_psd(self, coefficients):
        """Compute power spectral density from spherical harmonic coefficients.

        Args:
            coefficients: SH coefficients [batch, channels, nlat+1, nlon//2+1] (complex)

        Returns:
            psd: Power spectral density [batch, channels, max_k] (real)
        """
        batch_size, num_channels, nlat_spec, nlon_spec = coefficients.shape

        eps = 1e-7

        # Maximum wavenumber
        max_k = nlat_spec - 1

        # Replaced in-place tensor writes with list+stack to fix gradient checkpointing
        # (in-place ops on pre-allocated tensors corrupt recomputation during backward)
        # Original code (commented out):
        # psd = torch.zeros(
        #     batch_size,
        #     num_channels,
        #     max_k,
        #     device=coefficients.device,
        #     dtype=coefficients.real.dtype,
        # )
        powers = []

        # Compute power for each wavenumber k
        # For real SHT: coefficients are complex (k, m) where k goes from 0 to nlat-1
        # Use .real**2 + .imag**2 instead of torch.abs(complex)**2 to avoid
        # CUDA driver error: invalid argument on non-contiguous complex SHT output
        for k in range(max_k):
            # Sum over all m for this k (m ranges from 0 to k)
            # Power is |coefficient|^2 = real^2 + imag^2
            c = coefficients[:, :, k, : k + 1]
            power_k = torch.sum(c.real ** 2 + c.imag ** 2, dim=-1)
            # Account for negative wavenumbers (multiply by 2, except m=0)
            if k > 0:
                c0 = coefficients[:, :, k, 0]
                power_k = 2 * power_k - (c0.real ** 2 + c0.imag ** 2)

            # psd[:, :, k] = power_k + eps  # original in-place write
            powers.append(power_k + eps)

        # return psd  # original
        return torch.stack(powers, dim=-1)

    def _compute_coherence(self, pred_coeffs, target_coeffs, pred_psd, target_psd):
        """Compute spectral coherence between prediction and target.

        Coherence_k = |pred·target| / sqrt(PSD_pred_k * PSD_target_k)

        For complex coefficients, we use the magnitude of the inner product.

        Args:
            pred_coeffs: Prediction SH coefficients [batch, channels, nlat+1, nlon//2+1] (complex)
            target_coeffs: Target SH coefficients [batch, channels, nlat+1, nlon//2+1] (complex)
            pred_psd: Prediction PSD [batch, channels, max_k]
            target_psd: Target PSD [batch, channels, max_k]

        Returns:
            coherence: Spectral coherence [batch, channels, max_k] (real, in [0, 1])
        """
        batch_size, num_channels, nlat_spec, nlon_spec = pred_coeffs.shape
        max_k = nlat_spec - 1

        eps = 1e-7

        # Replaced in-place tensor writes with list+stack to fix gradient checkpointing
        # (in-place ops on pre-allocated tensors corrupt recomputation during backward)
        # Original code (commented out):
        # coherence = torch.zeros(
        #     batch_size,
        #     num_channels,
        #     max_k,
        #     device=pred_coeffs.device,
        #     dtype=pred_coeffs.real.dtype,
        # )
        coherences = []

        # Compute cross-spectrum for each wavenumber
        for k in range(max_k):
            # Cross-spectrum magnitude without torch.conj — conj(pred)*target backward
            # triggers CUDA driver error: invalid argument on A100 GPUs.
            # Use explicit real/imag: Re(<pc,tc>) = sum(pr*tr + pi*ti),
            #                        Im(<pc,tc>) = sum(pr*ti - pi*tr)
            pr = pred_coeffs[:, :, k, : k + 1].real
            pi = pred_coeffs[:, :, k, : k + 1].imag
            tr = target_coeffs[:, :, k, : k + 1].real
            ti = target_coeffs[:, :, k, : k + 1].imag
            re_k = torch.sum(pr * tr + pi * ti, dim=-1)
            im_k = torch.sum(pr * ti - pi * tr, dim=-1)
            # Account for negative wavenumbers
            if k > 0:
                pr0 = pred_coeffs[:, :, k, 0].real
                pi0 = pred_coeffs[:, :, k, 0].imag
                tr0 = target_coeffs[:, :, k, 0].real
                ti0 = target_coeffs[:, :, k, 0].imag
                re_k = 2 * re_k - (pr0 * tr0 + pi0 * ti0)
                im_k = 2 * im_k - (pr0 * ti0 - pi0 * tr0)

            cross_spec_magnitude = (re_k ** 2 + im_k ** 2 + eps).sqrt()
            denom = torch.sqrt(pred_psd[:, :, k] * target_psd[:, :, k] + eps)
            coh_k = cross_spec_magnitude / (denom + eps)

            # Clamp coherence to valid range [0, 1] (coherence is always non-negative)
            coh_k = torch.clamp(coh_k, 0.0, 1.0)
            # coherence[:, :, k] = coh_k  # original in-place write
            coherences.append(coh_k)

        # return coherence  # original
        return torch.stack(coherences, dim=-1)

    def forward(self, prediction, target, weights=None):
        """Compute AMSE loss between prediction and target.

        Args:
            prediction: Model prediction [batch, channels, lat, lon]
            target: Ground truth [batch, channels, lat, lon]
            weights: Optional feature weights [channels]

        Returns:
            loss: Scalar loss value
        """
        batch_size = prediction.shape[0]
        num_channels = prediction.shape[1]

        # Transform to spherical harmonic space (per channel)
        # Output: [batch, channels, nlat+1, nlon//2+1] (complex)
        with torch.amp.autocast('cuda', enabled=False):

            prediction_f32 = prediction.float()
            target_f32 = target.float()

            pred_coeffs = self.sht(prediction_f32).contiguous()
            target_coeffs = self.sht(target_f32).contiguous()

        # Compute power spectral density for each wavenumber
        pred_psd = self._compute_psd(pred_coeffs)  # [batch, channels, max_k]
        target_psd = self._compute_psd(target_coeffs)  # [batch, channels, max_k]

        # Compute spectral coherence
        coherence = self._compute_coherence(
            pred_coeffs, target_coeffs, pred_psd, target_psd
        )

        # AMSE formula: amplitude term + decorrelation term
        amplitude_term = (torch.sqrt(pred_psd) - torch.sqrt(target_psd)) ** 2

        max_psd = torch.max(pred_psd, target_psd)
        decorrelation_term = 2.0 * max_psd * (1.0 - coherence)

        # Combine terms
        amse_per_scale = amplitude_term + decorrelation_term  # [batch, channels, max_k]

        # Average over scales
        amse_per_channel = torch.mean(amse_per_scale, dim=-1)  # [batch, channels]

        # Apply feature weights if provided
        if weights is not None:
            weights = weights.to(amse_per_channel.device)
            amse_per_channel = amse_per_channel * weights.unsqueeze(0)

        # Average over batch and channels
        loss = torch.mean(amse_per_channel)

        # Safety check for NaN
        if torch.isnan(loss):
            logging.warning(
                "NaN detected in AMSE loss computation. "
                f"amplitude_term: {torch.isnan(amplitude_term).any()}, "
                f"decorrelation_term: {torch.isnan(decorrelation_term).any()}, "
                f"coherence: {torch.isnan(coherence).any()}, "
                f"pred_psd: {torch.isnan(pred_psd).any()}, "
                f"target_psd: {torch.isnan(target_psd).any()}"
            )
            # Return zero loss with grad_fn so backward() can proceed without crashing.
            # torch.tensor(...) would create a detached leaf with requires_grad=False,
            # which causes "element 0 of tensors does not require grad" in backward.
            loss = prediction.mean() * 0.0

        return loss


class TKdVAMSELoss(torch.nn.Module):
    """1D Fourier AMSE loss for tKdV physical-space fields.

    Receives (batch, J) real physical fields, converts to spectral via the
    same phys2spec convention as TKdVSolver (1/J normalization, k=0 and
    Nyquist zeroed), then applies the AMSE formula of Subich et al. 2025.
    """

    def __init__(self, J: int, D: float = 1.0):
        super().__init__()
        self.J = J
        # wavenumbers to include: skip k=0 (mean) and k=J//2 (Nyquist)
        self.register_buffer(
            "active_k",
            torch.cat([torch.arange(1, J // 2), torch.arange(J // 2 + 1, J)]),
        )

    def _phys2spec(self, u: torch.Tensor) -> torch.Tensor:
        u_hat = torch.fft.fft(u.double(), dim=-1) / self.J
        u_hat = u_hat.clone()
        u_hat[..., 0] = 0.0
        u_hat[..., self.J // 2] = 0.0
        return u_hat

    def forward(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_hat = self._phys2spec(prediction.float())
        targ_hat = self._phys2spec(target.float())

        # select active modes: (batch, n_active)
        p = pred_hat[..., self.active_k]
        t = targ_hat[..., self.active_k]

        eps = 1e-7

        pred_psd = p.real ** 2 + p.imag ** 2 + eps   # (batch, n_active)
        targ_psd = t.real ** 2 + t.imag ** 2 + eps

        cross_re = p.real * t.real + p.imag * t.imag
        cross_im = p.real * t.imag - p.imag * t.real
        cross_mag = (cross_re ** 2 + cross_im ** 2 + eps).sqrt()
        coherence = (cross_mag / (pred_psd * targ_psd + eps).sqrt()).clamp(0.0, 1.0)

        amplitude_term = (pred_psd.sqrt() - targ_psd.sqrt()) ** 2
        decorrelation_term = 2.0 * torch.max(pred_psd, targ_psd) * (1.0 - coherence)

        loss = (amplitude_term + decorrelation_term).mean()

        if torch.isnan(loss):
            logging.warning("NaN detected in TKdVAMSELoss.")
            loss = prediction.mean() * 0.0

        return loss.float()
