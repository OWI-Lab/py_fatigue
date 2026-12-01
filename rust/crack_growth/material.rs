use super::{GrowthError, Nasgro, positive};
use crate::curves::{Curve, CurveKind};

#[derive(Clone, Copy)]
pub enum Material<'a> {
    Nasgro(Nasgro),
    PowerLaw(PowerLaw<'a>),
}

#[derive(Clone, Copy)]
pub struct PowerLaw<'a> {
    curve: Curve<'a>,
    toughness: f64,
    walker_exponent: f64,
}

impl<'a> Material<'a> {
    pub fn power_law(
        slopes: &'a [f64],
        intercepts: &'a [f64],
        knees: &'a [f64],
        [threshold, toughness]: [f64; 2],
        walker_exponent: f64,
    ) -> Result<Self, GrowthError> {
        if !threshold.is_finite()
            || threshold < 0.0
            || toughness.is_nan()
            || toughness <= threshold
            || !(0.0..=1.0).contains(&walker_exponent)
            || !slopes.iter().copied().all(positive)
            || !intercepts.iter().copied().all(positive)
            || !knees.iter().copied().all(positive)
            || knees.windows(2).any(|pair| pair[0] >= pair[1])
        {
            return Err(GrowthError::Material);
        }
        let curve = Curve::new(
            slopes,
            intercepts,
            knees,
            [threshold, f64::INFINITY],
            CurveKind::SifToGrowth,
        )
        .map_err(|_| GrowthError::Material)?;
        Ok(Self::PowerLaw(PowerLaw {
            curve,
            toughness,
            walker_exponent,
        }))
    }

    pub(super) fn valid(self) -> bool {
        match self {
            Self::Nasgro(curve) => curve.valid(),
            Self::PowerLaw(_) => true,
        }
    }

    pub(super) fn toughness(self) -> f64 {
        match self {
            Self::Nasgro(curve) => curve.toughness,
            Self::PowerLaw(curve) => curve.toughness,
        }
    }

    pub(super) fn rate(
        self,
        length: f64,
        k_min: f64,
        k_max: f64,
        range_factor: f64,
    ) -> Result<f64, GrowthError> {
        match self {
            Self::Nasgro(curve) => curve.rate_for_length(Some(length), k_min, k_max, range_factor),
            Self::PowerLaw(law) => law.rate(k_min, k_max, range_factor),
        }
    }
}

impl PowerLaw<'_> {
    fn rate(self, k_min: f64, k_max: f64, range_factor: f64) -> Result<f64, GrowthError> {
        let range = k_max - k_min;
        let driving = if self.walker_exponent == 1.0 {
            range
        } else {
            // ΔK / (1 - R)^(1 - γ), evaluated without subtracting a rounded R.
            k_max * (range / k_max).powf(self.walker_exponent)
        };
        let rate = self
            .curve
            .evaluate(driving * range_factor)
            .map_err(|_| GrowthError::NonFinite)?;
        if !rate.is_finite() {
            return Err(GrowthError::NonFinite);
        }
        Ok(rate)
    }
}
