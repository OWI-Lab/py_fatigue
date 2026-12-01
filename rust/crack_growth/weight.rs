use std::f64::consts::PI;

use super::positive;
use super::surface::{interpolate, interpolation_cell};

// NASGRO 3 Appendix C, Tables C8 and C9. At each node: uniform and
// bending factors at the deepest tip, then at the surface tip.
#[allow(clippy::approx_constant)] // Decimal entries are published coefficients.
const PLATE_REFERENCE: [[[[f64; 4]; 3]; 3]; 5] = [
    [
        [
            [1.1445, 0.8825, 0.6110, 0.5772],
            [1.4504, 0.6793, 0.7802, 0.6464],
            [1.7620, 0.3063, 1.1155, 0.7431],
        ],
        [
            [1.0945, 0.8292, 0.7817, 0.7301],
            [1.2409, 0.5291, 0.9402, 0.7694],
            [1.3672, 0.1070, 1.1583, 0.7358],
        ],
        [
            [1.0400, 0.7411, 1.1595, 1.0778],
            [1.0672, 0.3348, 1.2328, 1.0184],
            [1.0883, -0.1149, 1.3772, 0.9716],
        ],
    ],
    [
        [
            [1.1452, 0.8727, 0.6133, 0.5809],
            [1.4595, 0.6697, 0.7900, 0.6524],
            [1.7744, 0.3071, 1.1477, 0.7646],
        ],
        [
            [1.0950, 0.8243, 0.7824, 0.7315],
            [1.2442, 0.5170, 0.9456, 0.7856],
            [1.3699, 0.1047, 1.2008, 0.8008],
        ],
        [
            [1.0260, 0.7398, 1.1544, 1.0740],
            [1.0579, 0.3322, 1.2389, 1.0114],
            [1.0846, -0.1172, 1.3892, 0.9652],
        ],
    ],
    [
        [
            [1.1577, 0.8683, 0.6265, 0.5981],
            [1.5126, 0.6794, 0.8438, 0.6934],
            [1.8662, 0.3439, 1.3154, 0.8654],
        ],
        [
            [1.1140, 0.8330, 0.8029, 0.7519],
            [1.2915, 0.5270, 1.0127, 0.8327],
            [1.4254, 0.1257, 1.4012, 0.9312],
        ],
        [
            [1.0525, 0.7602, 1.1969, 1.1079],
            [1.1046, 0.3572, 1.3475, 1.0634],
            [1.1093, -0.1080, 1.5539, 1.0358],
        ],
    ],
    [
        [
            [1.1764, 0.8904, 0.6415, 0.6158],
            [1.5742, 0.7248, 0.9045, 0.7438],
            [1.9849, 0.4033, 1.5056, 0.9704],
        ],
        [
            [1.1442, 0.8625, 0.8351, 0.7816],
            [1.3617, 0.5803, 1.1106, 0.8906],
            [1.5117, 0.1678, 1.6159, 1.0215],
        ],
        [
            [1.1023, 0.7982, 1.2855, 1.1769],
            [1.1816, 0.4072, 1.5215, 1.1759],
            [1.1623, -0.0856, 1.8229, 1.1820],
        ],
    ],
    [
        [
            [1.2047, 0.9191, 0.6739, 0.6446],
            [1.6720, 0.7925, 1.0240, 0.8320],
            [2.2010, 0.5102, 1.8964, 1.1794],
        ],
        [
            [1.1885, 0.8987, 0.9036, 0.8386],
            [1.4825, 0.6619, 1.3151, 1.0150],
            [1.6849, 0.2524, 2.1102, 1.2791],
        ],
        [
            [1.1685, 0.8556, 1.4957, 1.3633],
            [1.3089, 0.4981, 1.9284, 1.4785],
            [1.2767, -0.0329, 2.4905, 1.5360],
        ],
    ],
];

// NASA TM-111707, Tables 1 and 2. At each node: uniform and linearly
// increasing (x/a) factors at the deepest tip, then at the surface tip.
const CYLINDER_INTERNAL: [[[[f64; 4]; 3]; 3]; 4] = [
    [
        [
            [1.056, 0.647, 0.615, 0.085],
            [1.395, 0.767, 0.871, 0.171],
            [2.530, 1.174, 1.554, 0.363],
        ],
        [
            [1.011, 0.646, 0.745, 0.119],
            [1.149, 0.694, 0.916, 0.181],
            [1.600, 0.889, 1.334, 0.307],
        ],
        [
            [0.987, 0.701, 1.080, 0.182],
            [1.010, 0.709, 1.116, 0.200],
            [1.070, 0.730, 1.132, 0.218],
        ],
    ],
    [
        [
            [1.091, 0.661, 0.614, 0.083],
            [1.384, 0.764, 0.817, 0.150],
            [2.059, 1.033, 1.300, 0.291],
        ],
        [
            [1.045, 0.659, 0.760, 0.122],
            [1.160, 0.710, 0.919, 0.197],
            [1.510, 0.854, 1.231, 0.271],
        ],
        [
            [1.003, 0.707, 1.113, 0.190],
            [1.023, 0.714, 1.155, 0.207],
            [1.129, 0.774, 1.286, 0.247],
        ],
    ],
    [
        [
            [1.097, 0.666, 0.606, 0.079],
            [1.405, 0.776, 0.797, 0.141],
            [1.959, 0.996, 1.201, 0.262],
        ],
        [
            [1.057, 0.666, 0.770, 0.123],
            [1.193, 0.715, 0.924, 0.174],
            [1.443, 0.828, 1.219, 0.263],
        ],
        [
            [1.009, 0.713, 1.128, 0.194],
            [1.041, 0.726, 1.191, 0.214],
            [1.105, 0.768, 1.316, 0.248],
        ],
    ],
    [
        [
            [1.115, 0.673, 0.607, 0.079],
            [1.427, 0.783, 0.791, 0.138],
            [1.872, 0.960, 1.179, 0.253],
        ],
        [
            [1.072, 0.672, 0.777, 0.125],
            [1.217, 0.723, 0.936, 0.176],
            [1.393, 0.806, 1.219, 0.259],
        ],
        [
            [1.015, 0.715, 1.140, 0.197],
            [1.050, 0.729, 1.219, 0.221],
            [1.090, 0.760, 1.348, 0.255],
        ],
    ],
];
#[allow(clippy::approx_constant)] // Decimal entries are published coefficients.
const CYLINDER_EXTERNAL: [[[[f64; 4]; 3]; 3]; 4] = [
    [
        [
            [1.237, 0.719, 0.594, 0.076],
            [1.641, 0.867, 0.648, 0.089],
            [2.965, 1.336, 1.293, 0.271],
        ],
        [
            [1.175, 0.709, 0.809, 0.132],
            [1.452, 0.806, 0.934, 0.170],
            [2.119, 1.046, 1.492, 0.329],
        ],
        [
            [1.054, 0.725, 1.202, 0.214],
            [1.146, 0.760, 1.354, 0.256],
            [1.305, 0.817, 1.594, 0.327],
        ],
    ],
    [
        [
            [1.193, 0.700, 0.611, 0.079],
            [1.655, 0.868, 0.693, 0.105],
            [2.732, 1.255, 1.207, 0.245],
        ],
        [
            [1.136, 0.692, 0.796, 0.130],
            [1.403, 0.785, 0.959, 0.182],
            [1.942, 0.984, 1.425, 0.315],
        ],
        [
            [1.044, 0.722, 1.185, 0.209],
            [1.117, 0.746, 1.318, 0.250],
            [1.236, 0.797, 1.560, 0.315],
        ],
    ],
    [
        [
            [1.162, 0.691, 0.612, 0.080],
            [1.640, 0.861, 0.786, 0.134],
            [2.510, 1.178, 1.160, 0.242],
        ],
        [
            [1.109, 0.685, 0.793, 0.130],
            [1.360, 0.773, 0.994, 0.195],
            [1.727, 0.914, 1.400, 0.318],
        ],
        [
            [1.030, 0.720, 1.163, 0.204],
            [1.094, 0.743, 1.286, 0.243],
            [1.156, 0.777, 1.498, 0.302],
        ],
    ],
    [
        [
            [1.147, 0.685, 0.612, 0.080],
            [1.584, 0.839, 0.806, 0.142],
            [2.298, 1.099, 1.262, 0.277],
        ],
        [
            [1.096, 0.680, 0.788, 0.128],
            [1.310, 0.755, 0.984, 0.192],
            [1.565, 0.858, 1.378, 0.309],
        ],
        [
            [1.025, 0.718, 1.156, 0.202],
            [1.078, 0.738, 1.266, 0.236],
            [1.118, 0.765, 1.453, 0.286],
        ],
    ],
];

enum OpeningProfile {
    Polynomial([f64; 4]),
    InternalPressure { radius_ratio: f64, internal: bool },
}

impl OpeningProfile {
    fn at(&self, x_over_t: f64) -> f64 {
        match *self {
            Self::Polynomial([p0, p1, p2, p3]) => {
                p0 + x_over_t * (p1 + x_over_t * (p2 + x_over_t * p3))
            }
            Self::InternalPressure {
                radius_ratio: r,
                internal,
            } => {
                let radius = if internal {
                    r + x_over_t
                } else {
                    r + 1.0 - x_over_t
                };
                let hoop = r * r / (2.0 * r + 1.0) * (1.0 + ((r + 1.0) / radius).powi(2));
                // Pressure opens an axial crack directly when it reaches the bore.
                hoop + f64::from(u8::from(internal))
            }
        }
    }
}

fn references<const N: usize>(
    table: &[[[[f64; 4]; 3]; 3]; N],
    ratio_axis: &[f64; N],
    ratio: f64,
    shape: f64,
    depth: f64,
) -> Option<[f64; 4]> {
    let (row, x) = interpolation_cell(ratio_axis, ratio)?;
    let (column, y) = interpolation_cell(&[0.2, 0.4, 1.0], shape)?;
    let (layer, z) = interpolation_cell(&[0.2, 0.5, 0.8], depth)?;
    Some(std::array::from_fn(|tip| {
        let at_shape = |i: usize, j: usize| {
            let at_depth = &table[i][j];
            interpolate(at_depth[layer][tip], at_depth[layer + 1][tip], z)
        };
        let at_ratio = |i| interpolate(at_shape(i, column), at_shape(i, column + 1), y);
        interpolate(at_ratio(row), at_ratio(row + 1), x)
    }))
}

pub(super) fn surface_plate_factors(
    a: f64,
    c: f64,
    half_width: f64,
    t: f64,
    profile: [f64; 4],
) -> Option<[f64; 2]> {
    if ![a, c, half_width, t].into_iter().all(positive) || !profile.into_iter().all(f64::is_finite)
    {
        return None;
    }
    let depth = a / t;
    let [a0, ab, c0, cb] = references(
        &PLATE_REFERENCE,
        &[0.0, 0.1, 0.4, 0.6, 0.8],
        c / half_width,
        a / c,
        depth,
    )?;
    // The bending reference is 1 - 2x/t. The weight function uses x/a.
    let factors = [a0, (a0 - ab) / (2.0 * depth), c0, (c0 - cb) / (2.0 * depth)];
    weighted_factors(a, c, depth, factors, OpeningProfile::Polynomial(profile))
}

pub(super) fn longitudinal_pipe_factors(
    a: f64,
    c: f64,
    inner_radius: f64,
    t: f64,
    internal: bool,
) -> Option<[f64; 2]> {
    if ![a, c, inner_radius, t, inner_radius + t]
        .into_iter()
        .all(positive)
    {
        return None;
    }
    let radius_ratio = inner_radius / t;
    let depth_ratio = a / t;
    let table = if internal {
        &CYLINDER_INTERNAL
    } else {
        &CYLINDER_EXTERNAL
    };
    let factors = references(
        table,
        &[1.0, 2.0, 4.0, 10.0],
        radius_ratio,
        a / c,
        depth_ratio,
    )?;
    let profile = OpeningProfile::InternalPressure {
        radius_ratio,
        internal,
    };
    weighted_factors(a, c, depth_ratio, factors, profile)
}

fn weighted_factors(
    a: f64,
    c: f64,
    depth_ratio: f64,
    [a0, a1, c0, c1]: [f64; 4],
    profile: OpeningProfile,
) -> Option<[f64; 2]> {
    // Match the constant and linear reference moments in TM-111707
    // equations 5–8. Divide them by each tip's weight function prefactor.
    let ellipse = (1.0 + 1.464 * (a / c).powf(1.65)).sqrt();
    let deep_scale = PI / (2.0f64.sqrt() * ellipse);
    let surface_scale = PI / (2.0 * ellipse);
    let d0 = deep_scale * a0 - 4.0;
    let d1 = deep_scale * a1 - 32.0 / 15.0;
    let deep_m3 = 12.0 * (d0 / 2.0 - d1);
    let deep_m1 = d0 - deep_m3 / 2.0;
    let s0 = surface_scale * c0 - 1.5;
    let s1 = surface_scale * c1 - 1.0 / 3.0;
    let surface_m2 = 90.0 * (s1 - s0 / 3.0);
    let surface_m1 = 2.0 * (s0 - surface_m2 / 6.0);
    let surface_m3 = -1.0 - surface_m1 - surface_m2;

    let mut deep = 0.0;
    let mut surface = 0.0;
    for (u, w) in QUADRATURE {
        // Substitute x/a = 1-u² at the deepest tip and x/a = u² at
        // the surface tip to remove the square-root singularities.
        deep += w
            * profile.at(depth_ratio * (1.0 - u * u))
            * (1.0 + u * (deep_m1 + u * (3.0 + u * deep_m3)));
        surface += w
            * profile.at(depth_ratio * u * u)
            * (1.0 + u * (surface_m1 + u * (surface_m2 + u * surface_m3)));
    }
    let scale = 2.0 * (a / PI).sqrt();
    let factors = [scale * 2.0f64.sqrt() * deep, scale * 2.0 * surface];
    factors.into_iter().all(positive).then_some(factors)
}

// Eight-point Gauss–Legendre nodes and weights mapped to [0, 1].
// The transformed cubic stress integral is polynomial (degree ≤ 9).
const QUADRATURE: [(f64, f64); 8] = [
    (0.0198550717512319, 0.0506142681451881),
    (0.101666761293187, 0.111190517226687),
    (0.237233795041836, 0.156853322938944),
    (0.408282678752175, 0.181341891689181),
    (0.591717321247825, 0.181341891689181),
    (0.762766204958164, 0.156853322938944),
    (0.898333238706813, 0.111190517226687),
    (0.980144928248768, 0.0506142681451881),
];
