// Every number on the page, copied from the technical report's tables and the data records of its figures
// (paper/tr-work-20261117: tables/report/*.tex, tables/pretraining-sota.tex, figures/report/*/source.json,
// scripts/report/render_pretraining-sota-wide.py, scripts/report/render_pretraining-real-wide.py).
// Success in percent; losses x 1e-3. LIBERO-Plus: corrected instructions (every non-language variant receives its
// task's training instruction), as in the report.

const SPACES = [
  { key: "wan", name: "Wan VAE", kind: "recon", color: "#D9820F", fill: "#F5A83D",
    about: "Latent of the Wan2.2 video generator's VAE, used in its native form." },
  { key: "flux2", name: "FLUX.2 AE", kind: "recon", color: "#A93E2C", fill: "#C9644A",
    about: "Latent of the FLUX.2 image generator's autoencoder, used in its native form." },
  { key: "siglip", name: "SigLIP 2", kind: "repr", color: "#3E8FC4", fill: "#ABCCF5",
    about: "Language–image encoder; features projected to 32 channels by a frozen PCA." },
  { key: "dino", name: "DINOv3", kind: "repr", color: "#2346B8", fill: "#5D8DFD",
    about: "Self-supervised image encoder; features projected to 32 channels by a frozen PCA." },
  { key: "vggt", name: "VGGT-Ω", kind: "repr", color: "#4A8B32", fill: "#88B06D",
    about: "Geometry encoder; features projected to 32 channels by a frozen PCA." },
  { key: "vjepa", name: "V-JEPA 2.1", kind: "repr", color: "#7B45C2", fill: "#A48CE6",
    about: "Self-supervised video encoder; features projected to 32 channels by a frozen PCA." },
];

// Single spaces trained from scratch (tables/report/single-space-libero-compact-wide.tex and the RoboTwin
// table). RoboTwin: 50 tasks x 100 episodes per condition; LIBERO: 40 tasks x 50 trials; LIBERO-Plus: 10,030 tasks.
const SINGLE = {
  wan:    { c2c: 72.0, c2r: 1.0,  libero: 94.5, plus: 64.0 },
  flux2:  { c2c: 76.6, c2r: 1.0,  libero: 95.2, plus: 62.8 },
  siglip: { c2c: 81.4, c2r: 16.2, libero: 97.9, plus: 73.4 },
  dino:   { c2c: 79.7, c2r: 6.1,  libero: 97.2, plus: 71.4 },
  vggt:   { c2c: 81.8, c2r: 22.2, libero: 97.8, plus: 75.2 },
  vjepa:  { c2c: 84.3, c2r: 20.5, libero: 98.0, plus: 71.2 },
};

// LIBERO-Plus success by perturbation category (tables/report/single-space-libero-compact-wide.tex).
const CATEGORIES = ["Camera", "Noise", "Background", "Light", "Robot", "Layout", "Language"];
const CATEGORY_ABOUT = {
  Camera: "camera viewpoint", Noise: "sensor noise", Background: "background", Light: "lighting",
  Robot: "robot initial state", Layout: "object layout", Language: "language instruction",
};
const PLUS_BY_CATEGORY = {
  wan:    [44.7, 72.1, 22.9, 84.1, 74.1, 72.7, 70.9],
  flux2:  [55.6, 69.0, 29.0, 88.7, 50.2, 70.4, 73.7],
  siglip: [46.7, 84.1, 88.1, 98.1, 47.8, 77.4, 83.1],
  dino:   [68.0, 82.3, 56.8, 93.0, 44.3, 75.8, 80.5],
  vggt:   [64.9, 84.6, 84.6, 89.6, 44.5, 80.1, 85.1],
  vjepa:  [55.7, 84.4, 54.6, 97.0, 48.4, 77.8, 82.4],
};
// V-JEPA 2.1 aligned to Wan VAE (tables/report/coupling-complement-pair.tex); overall 75.9 and 77.3.
const PLUS_ALIGNED_TO_WAN = {
  repa: [46.5, 85.3, 69.0, 98.1, 72.6, 79.9, 84.5],
  ff:   [48.3, 88.4, 73.9, 97.0, 73.7, 79.5, 84.8],
};

// figures/report/measurement-validity/source.json: the 21 flow-matching-only configurations on each benchmark;
// loss = AgiBot pretraining action loss (30k-40k mean).
const MEASURE = {
  robotwin: [
    ["wan", "Wan VAE", null, null, 8.849, 71.96, 0.98],
    ["flux2", "FLUX.2 AE", null, null, 8.723, 76.6, 1.02],
    ["siglip", "SigLIP 2", null, null, 8.823, 81.36, 16.18],
    ["dino", "DINOv3", null, null, 8.432, 79.74, 6.1],
    ["vggt", "VGGT-Ω", null, null, 8.242, 81.84, 22.2],
    ["vjepa", "V-JEPA 2.1", null, null, 7.915, 84.28, 20.52],
    ["wan", "Wan VAE + DINOv3", "dino", "Fusion", 8.499, 81.5, 3.72],
    ["wan", "Wan VAE + DINOv3", "dino", "Joint Attention", 8.349, 83.74, 3.82],
    ["wan", "Wan VAE + DINOv3", "dino", "Multi-expert", 8.23, 83.78, 1.62],
    ["vjepa", "V-JEPA 2.1 + VGGT-Ω", "vggt", "Fusion", 7.777, 83.38, 23.64],
    ["vjepa", "V-JEPA 2.1 + VGGT-Ω", "vggt", "Joint Attention", 7.85, 84.7, 29.12],
    ["vjepa", "V-JEPA 2.1 + VGGT-Ω", "vggt", "Multi-expert", 7.807, 85.72, 26.98],
    ["vjepa", "V-JEPA 2.1 + SigLIP 2", "siglip", "Fusion", 7.854, 85.56, 22.6],
    ["vjepa", "V-JEPA 2.1 + SigLIP 2", "siglip", "Joint Attention", 8.026, 86.78, 25.8],
    ["vjepa", "V-JEPA 2.1 + SigLIP 2", "siglip", "Multi-expert", 7.973, 86.64, 25.08],
    ["vjepa", "V-JEPA 2.1 + DINOv3", "dino", "Fusion", 7.746, 84.26, 13.58],
    ["vjepa", "V-JEPA 2.1 + DINOv3", "dino", "Joint Attention", 7.744, 85.36, 18.52],
    ["vjepa", "V-JEPA 2.1 + DINOv3", "dino", "Multi-expert", 7.728, 84.58, 13.06],
    ["vjepa", "V-JEPA 2.1 + Wan VAE", "wan", "Fusion", 8.018, 82.4, 2.42],
    ["vjepa", "V-JEPA 2.1 + Wan VAE", "wan", "Joint Attention", 7.748, 84.58, 4.06],
    ["vjepa", "V-JEPA 2.1 + Wan VAE", "wan", "Multi-expert", 7.695, 85.04, 16.48],
  ],
  liberoPlus: [
    ["wan", "Wan VAE", null, null, 8.849, 64.03],
    ["flux2", "FLUX.2 AE", null, null, 8.723, 62.84],
    ["siglip", "SigLIP 2", null, null, 8.823, 73.38],
    ["dino", "DINOv3", null, null, 8.432, 71.39],
    ["vggt", "VGGT-Ω", null, null, 8.242, 75.22],
    ["vjepa", "V-JEPA 2.1", null, null, 7.915, 71.19],
    ["wan", "Wan VAE + DINOv3", "dino", "Fusion", 8.499, 76.54],
    ["wan", "Wan VAE + SigLIP 2", "siglip", "Fusion", 8.648, 74.86],
    ["wan", "Wan VAE + V-JEPA 2.1", "vjepa", "Fusion", 7.931, 75.49],
    ["wan", "Wan VAE + VGGT-Ω", "vggt", "Fusion", 8.405, 77.33],
    ["vjepa", "V-JEPA 2.1 + DINOv3", "dino", "Fusion", 7.746, 74.45],
    ["vjepa", "V-JEPA 2.1 + SigLIP 2", "siglip", "Fusion", 7.854, 76.09],
    ["vjepa", "V-JEPA 2.1 + VGGT-Ω", "vggt", "Fusion", 7.777, 76.99],
    ["dino", "DINOv3 + SigLIP 2", "siglip", "Fusion", 8.107, 73.37],
    ["wan", "Wan VAE + DINOv3", "dino", "Joint Attention", 8.349, 76.76],
    ["wan", "Wan VAE + DINOv3", "dino", "Multi-expert", 8.23, 74.45],
    ["vjepa", "V-JEPA 2.1 + DINOv3", "dino", "Joint Attention", 7.744, 74.79],
    ["vjepa", "V-JEPA 2.1 + DINOv3", "dino", "Multi-expert", 7.728, 74.28],
    ["vjepa", "V-JEPA 2.1 + VGGT-Ω", "vggt", "Joint Attention", 7.85, 75.36],
    ["vjepa", "V-JEPA 2.1 + VGGT-Ω", "vggt", "Multi-expert", 7.807, 77.1],
    ["vjepa", "V-JEPA 2.1 + Wan VAE", "wan", "Multi-expert", 7.695, 75.43],
  ],
  r: { clean: -0.80, random: -0.53, plus: -0.52 },
};

// The five couplings (Section 4.1, Table 7, Figure 7: training compute per step relative to one space).
const COUPLINGS = [
  { key: "repa", name: "REPA", family: "aligning", color: "#2F5FD0", compute: 1.01,
    about: "Aligns the world Transformer's hidden states with the future features of the second space." },
  { key: "ff", name: "Feature Forcing", family: "aligning", color: "#D47A06", compute: 1.34,
    about: "Also feeds the model its own prediction of the second space, made by an extra forward pass." },
  { key: "fusion", name: "Fusion", family: "input", color: "#4A8B32", compute: 1.00,
    about: "Adds the second space's tokens to the primary space's, position by position." },
  { key: "ja", name: "Joint Attention", family: "input", color: "#3B93C9", compute: 1.96,
    about: "Lets the two token sequences attend to each other in the last 24 world layers." },
  { key: "me", name: "Multi-expert", family: "input", color: "#858585", compute: 1.24,
    about: "Gives the second space a world Transformer of its own; the action expert reads both." },
];

// RoboTwin success of V-JEPA 2.1 with each second space (Table 8; self-pair from its caption): [C2C, C2R].
const PAIRS = [
  { second: "wan", name: "Wan VAE", alone: [72.0, 1.0],
    repa: [85.1, 29.4], ff: [86.4, 33.0], fusion: [82.4, 2.4], ja: [84.6, 4.1], me: [85.0, 16.5] },
  { second: "dino", name: "DINOv3", alone: [79.7, 6.1],
    repa: [87.4, 26.8], ff: [85.8, 35.8], fusion: [84.3, 13.6], ja: [85.4, 18.5], me: [84.6, 13.1] },
  { second: "siglip", name: "SigLIP 2", alone: [81.4, 16.2],
    repa: [85.8, 25.4], ff: [85.3, 34.3], fusion: [85.6, 22.6], ja: [86.8, 25.8], me: [86.6, 25.1] },
  { second: "vggt", name: "VGGT-Ω", alone: [81.8, 22.2],
    repa: [86.6, 25.5], ff: [85.5, 35.3], fusion: [83.4, 23.6], ja: [84.7, 29.1], me: [85.7, 27.0] },
  { second: "vjepa", name: "V-JEPA 2.1 (itself)", alone: [84.3, 20.5],
    repa: [84.1, 19.5], ff: [83.9, 31.1], fusion: [85.2, 24.2], ja: [84.2, 22.4], me: [85.6, 26.8] },
];
const PRIMARY_ALONE = [84.3, 20.5];

// Pretraining data (Figure 8): training hours per embodiment; 24,454 h in total, 2,096 h simulated.
const EMBODIMENTS = [
  ["AgiBot G1", 6702.9], ["Leju KUAVO 4 Pro", 4966.3], ["AgileX", 3143.4], ["Galaxea R1Lite", 2015.9],
  ["Astribot S1", 1581.8], ["ARX Lift2", 1507.6], ["Galaxea R1Pro", 1453.1], ["Tienkung", 1158.5],
  ["YAM", 1125.1], ["Realman Rs-02", 799.4],
];

// After 500,000 steps of pretraining and fine-tuning (the report's Section 5 figure; values from
// tables/pretraining-sota.tex and scripts/report/render_pretraining-sota-wide.py). The pretrained models carry the
// study's name, as in the report's figures.
const OURS = [
  { key: "wan", name: "VR4WAM (Wan VAE)", color: "#F5A83D" },
  { key: "vjepa", name: "VR4WAM (V-JEPA 2.1)", color: "#A48CE6" },
  { key: "ff", name: "VR4WAM (V-JEPA 2.1 + Wan VAE)", color: "#7B45C2", hatch: true },
];
// One entry per panel of that figure. ours: null = no value yet (the chart then lists the model without a bar).
// LIBERO-Plus: prior methods evaluated with the original task instructions where such a result exists (MiniWAM,
// La-JEPA); a dagger marks the four that are only reported with the released instructions.
const BENCHMARKS = [
  { key: "avg", name: "RoboTwin 2.0, average", unit: "success (%), mean of clean and randomized scenes", max: 100,
    note: "Trained on clean scenes; mean success in clean and randomized scenes. Prior methods as reported by PrismWAM and SLA.",
    ours: { wan: 73.8, vjepa: 78.0, ff: 78.0 },
    published: { "UniWAM": 71.3, "OpenWAM-α": 69.1, "Spatial Forcing": 68.7, "GigaBrain-0.7": 67.4, "4D-WAM": 61.7,
                 "π0.5": 58.4, "X-WAM": 47.9, "Fast-WAM": 39.9, "StarVLA": 24.8 } },
  { key: "robodojo", name: "RoboDojo", unit: "leaderboard overall score, memory-free policies", max: 25, score: true,
    note: "RoboDojo's score includes a memory dimension, so the comparison is among memory-free policies, those that act on the current RGB observation alone. Prior methods as reported by PrismWAM and the RoboDojo leaderboard.",
    ours: { wan: 17.8, vjepa: 18.8, ff: 20.8 },
    published: { "Xiaomi-Robotics-1": 20.1, "MachEmbodied-U0": 17.8, "OpenWAM-α": 17.2, "4D-WAM": 12.7,
                 "Spatial Forcing": 12.4, "π0.5": 11.4, "X-WAM": 7.7, "StarVLA": 6.4, "Fast-WAM": 3.5 } },
  { key: "robocasa", name: "RoboCasa-Panda", unit: "success (%), 24 single-arm kitchen tasks", max: 100,
    note: "Our models and Cosmos Policy train on 50 demonstrations per task, UWM on 1,000, and the other policies on 300. Prior methods as collected by SLA and Xiaomi-Robotics-1.",
    ours: { wan: 64.1, vjepa: 62.8, ff: 70.0 },
    published: { "Cosmos Policy": 67.1, "FLARE": 66.4, "GR00T-N1.6": 66.2, "Video Policy": 66.0, "GR00T-N1.5": 64.1,
                 "π0": 62.5, "π0.5": 62.1, "UWM": 60.8, "DreamGen": 57.6, "GR00T-N1": 49.6 } },
  { key: "plus", name: "LIBERO-Plus", unit: "success (%)", max: 100,
    note: "†: reported only with the released LIBERO-Plus instructions, which append the perturbation's parameters to the task instruction; every other bar uses the original task instructions. Prior methods as reported by MiniWAM, La-JEPA, and PrismWAM.",
    ours: { wan: 77.5, vjepa: 78.8, ff: 87.1 },
    published: { "π0.5": 85.7, "π-JEPA-WAM": 85.2, "Cosmos Policy": 84.9, "ImageWAM": 80.4, "StarVLA": 77.6,
                 "X-WAM†": 74.8, "Spatial Forcing†": 71.1, "4D-WAM†": 71.0, "Fast-WAM": 71.0, "π0": 70.5,
                 "OpenWAM-α†": 68.8 } },
];
// Real robots (the report's real-robot figure, scripts/report/render_pretraining-real-wide.py); pi0.5 fine-tuned
// with openpi on the same data. Tube insertion: successes of `trials` on a dual-arm Franka Research 3. Towel
// folding: completed folds over three 400 s rollouts on a dual-arm ARX X5 (a count, drawn on a 0-`max` axis).
const REAL = [
  { key: "tube_id", name: "Tube insertion, in domain", platform: "Franka", trials: 10,
    values: { wan: 6, vjepa: 6, ff: 8, pi05: 6 } },
  { key: "tube_ood", name: "Tube insertion, new positions", platform: "Franka", trials: 10,
    values: { wan: 3, vjepa: 4, ff: 7, pi05: 2 } },
  { key: "towel", name: "Towel folding", platform: "ARX X5", max: 10,
    values: { wan: 5, vjepa: 7, ff: 8, pi05: 7 } },
];
