"""Optional CIE Lab and Delta E 2000 evaluation under multiple illuminants."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _integrate(values: NDArray[np.float64], wavelengths: NDArray[np.float64], axis: int) -> NDArray[np.float64]:
    if hasattr(np, "trapezoid"):
        return np.trapezoid(values, wavelengths, axis=axis)
    return np.trapz(values, wavelengths, axis=axis)  # type: ignore[attr-defined]


@dataclass(frozen=True)
class _IlluminantData:
    values: NDArray[np.float64]
    white_xyz: NDArray[np.float64]
    normalisation: float


class ColourEvaluator:
    """Vectorised colour evaluation on the model's fixed wavelength grid."""

    def __init__(
        self,
        wavelengths_nm: ArrayLike,
        *,
        observer: str,
        illuminants: tuple[str, ...],
    ) -> None:
        try:
            import colour
        except ImportError as exc:
            raise RuntimeError(
                "CIE colour metrics need the 'colour' extra: "
                "pip install 'color-recipe-model[colour]'"
            ) from exc
        self._colour: Any = colour
        self.wavelengths = np.asarray(wavelengths_nm, dtype=float)
        if self.wavelengths.ndim != 1 or not np.all(np.diff(self.wavelengths) > 0):
            raise ValueError("Wavelengths must be a strictly increasing 1-D grid.")
        if observer not in colour.MSDS_CMFS:
            raise ValueError(f"Unknown CIE observer: {observer}")
        cmfs = colour.MSDS_CMFS[observer]
        if (
            self.wavelengths[0] < float(cmfs.wavelengths[0])
            or self.wavelengths[-1] > float(cmfs.wavelengths[-1])
        ):
            raise ValueError("Model wavelengths exceed the observer data range.")
        self.cmf = np.column_stack(
            [
                np.interp(self.wavelengths, cmfs.wavelengths, cmfs.values[:, index])
                for index in range(3)
            ]
        ).astype(float)
        self.illuminants: dict[str, _IlluminantData] = {}
        for name in illuminants:
            if name not in colour.SDS_ILLUMINANTS:
                raise ValueError(f"Unknown standard illuminant: {name}")
            distribution = colour.SDS_ILLUMINANTS[name]
            if (
                self.wavelengths[0] < float(distribution.wavelengths[0])
                or self.wavelengths[-1] > float(distribution.wavelengths[-1])
            ):
                raise ValueError(
                    f"Model wavelengths exceed illuminant {name} data range."
                )
            values = np.interp(
                self.wavelengths, distribution.wavelengths, distribution.values
            ).astype(float)
            denominator = float(
                _integrate(values * self.cmf[:, 1], self.wavelengths, axis=0)
            )
            normalisation = 100.0 / denominator
            white_xyz = normalisation * _integrate(
                values[:, None] * self.cmf, self.wavelengths, axis=0
            )
            self.illuminants[name] = _IlluminantData(
                values=values,
                white_xyz=np.asarray(white_xyz, dtype=float),
                normalisation=normalisation,
            )

    def lab(self, reflectance: ArrayLike, illuminant: str) -> NDArray[np.float64]:
        spectra = np.asarray(reflectance, dtype=float)
        if spectra.shape[-1] != self.wavelengths.size:
            raise ValueError("Spectrum width differs from the colour evaluator.")
        if np.any(spectra < 0.0) or np.any(spectra > 1.0):
            raise ValueError("Reflectance must be between 0 and 1.")
        data = self.illuminants[illuminant]
        weighted = (
            spectra[..., :, None]
            * data.values[None, :, None]
            * self.cmf[None, :, :]
        )
        xyz = data.normalisation * _integrate(
            weighted, self.wavelengths, axis=-2
        )
        ratio = xyz / data.white_xyz
        delta = 6.0 / 29.0
        transformed = np.where(
            ratio > delta**3,
            np.cbrt(ratio),
            ratio / (3.0 * delta**2) + 4.0 / 29.0,
        )
        return np.stack(
            (
                116.0 * transformed[..., 1] - 16.0,
                500.0 * (transformed[..., 0] - transformed[..., 1]),
                200.0 * (transformed[..., 1] - transformed[..., 2]),
            ),
            axis=-1,
        )

    def delta_e00(
        self,
        target_reflectance: ArrayLike,
        predicted_reflectance: ArrayLike,
        illuminant: str,
    ) -> NDArray[np.float64]:
        target_lab = self.lab(target_reflectance, illuminant)
        predicted_lab = self.lab(predicted_reflectance, illuminant)
        return np.asarray(
            self._colour.delta_E(target_lab, predicted_lab, method="CIE 2000"),
            dtype=float,
        )

