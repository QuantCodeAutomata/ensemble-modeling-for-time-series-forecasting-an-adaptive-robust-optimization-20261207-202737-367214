"""All experiment parameters (module-level variables; source in each comment)."""

# ---------------------------------------------------------------- synthetic generator (Appendix B.1)
SERIES_LENGTH = 4000  # T, number of regularly spaced steps per series (Appendix B.1)
TARGET_PERIOD = 500  # period of sin(2 pi t / period) in the target (Appendix B.1)
TARGET_NOISE_STD = 0.1  # std of eps(t) in y(t) = sin(.) + eps(t) (Appendix B.1)
N_MEMBERS = 10  # m, default ensemble size (Appendix B.1)
BIAS_RANGE = 0.5  # b_k ~ U(-BIAS_RANGE, BIAS_RANGE) (Appendix B.1)
STD_RANGE = 0.5  # sigma_k ~ U(0, STD_RANGE) (Appendix B.1)
DRIFT_BIAS_STD = 0.5  # sigma_drift: b'_k ~ N(0, sigma_drift) (Appendix B.1)
DRIFT_STD_RANGE = 0.5  # s_drift: sigma'_k ~ U(0, s_drift) (Appendix B.1)
SHIFT_FRACTION = 0.85  # sudden shift at t >= floor(0.85 T) (Appendix B.1)
SHIFT_STD = 0.5  # c_k ~ N(0, SHIFT_STD) for the sudden regime shift (Appendix B.1)
PERIODIC_PERIOD = 250  # period of the periodic drift (Appendix B.1)
PERIODIC_AMPLITUDE = 0.5  # A_k ~ U(0, PERIODIC_AMPLITUDE) (Appendix B.1)
PERSISTENT_RANGE = 0.5  # c_k ~ U(-PERSISTENT_RANGE, PERSISTENT_RANGE) (Appendix B.1)
DEGRADED_FRACTION = 0.3  # share of members that degrade (Appendix B.1)
DEGRADATION_RANGE = (0.5, 1.0)  # a_k ~ U(0.5, 1) (Appendix B.1)
CORRELATED_R = 0.9  # base-error correlation in the correlated-members scenario (Appendix B.1)
SEED_Y_OFFSET = 1000  # target uses seed 1000 + seed; not specified in the paper
N_SEEDS = 30  # independent paired realizations per configuration (Section 5)
SCENARIOS = ["none", "gradual", "sudden", "periodic", "persistent",
             "degradation", "degradation_best", "correlated"]  # Appendix B.1 order

# ---------------------------------------------------------------- common protocol (Section 5)
N_TRAIN = 2000  # training observations (Section 5)
N_VAL = 1000  # validation observations (Section 5)
N_TEST = 1000  # test observations (Section 5)
TRAIN_VAL_RATIO = 2 / 3  # share of pre-test history used for training (2:1 split, Section 5)
MIN_TRAIN = 20  # lower bound on the training length for short histories; not specified in the paper

# ---------------------------------------------------------------- validation grids (Table 7)
AR_TAU_GRID = [2, 3, 4, 5]  # Adaptive Ridge window tau (Table 7)
AR_LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # Adaptive Ridge regularization (Table 7)
ROLLING_W_GRID = [50, 100, 200, 500]  # rolling ridge window (Table 7)
ROLLING_REG_GRID = [1e-3, 1e-2, 1e-1]  # rolling ridge regularization (Table 7)
RLS_FORGET_GRID = [0.95, 0.98, 0.99, 0.999, 1.0]  # RLS forgetting factor (Table 7)
RIDGE_REG_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]  # static ridge regularization (Table 7)
PA_EPS_GRID = [0.0, 0.01, 0.05, 0.1, 0.5]  # PA-I epsilon (Table 7)
PA_C_GRID = [0.01, 0.1, 1.0, 10.0]  # PA-I aggressiveness C (Table 7)
EWA_WINDOW_GRID = [10, 50, 100, 200, 500, 0]  # windowed EWA window, 0 = full history (Table 7)
HEDGE_ETA_GRID = [0.0, 0.01, 0.05, 0.1, 0.5]  # Hedge learning rate, 0 = anytime sqrt(8 ln m / t)
FS_ETA_GRID = [0.01, 0.05, 0.1, 0.5, 1.0]  # Fixed Share learning rate (Table 7)
FS_ALPHA_GRID = [0.0, 1e-3, 1e-2, 5e-2, 1e-1]  # Fixed Share share rate (Table 7)
DISC_GAMMA_GRID = [0.99, 0.995, 0.999, 1.0]  # discounted ridge discount (Table 7)
DISC_REG_GRID = [1e-3, 1e-2, 1e-1]  # discounted ridge regularization (Table 7)
TREE_DEPTH_GRID = [2, 3]  # regression-tree stacker depth (Table 7)
GBRT_LR_GRID = [0.05, 0.1]  # GBRT stacker learning rate (Table 7)
GBRT_DEPTH_GRID = [2, 3]  # GBRT stacker depth (Table 7)
GBRT_TREES = 50  # GBRT stacker number of trees (Table 7)
STACKER_MIN_LEAF = 5  # minimum leaf size of tree stackers; not specified in the paper
GATE_TAU_GRID = [2, 5, 10]  # softmax-gate error-history length (Table 7)
GATE_REG_GRID = [0.0, 1e-4, 1e-3, 1e-2]  # softmax-gate regularization (Table 7)
GATE_EPOCHS = 250  # Adam epochs of the softmax gate; not specified in the paper
GATE_LR = 0.03  # Adam learning rate of the softmax gate; not specified in the paper
ADE_TAU_GRID = [5, 10]  # ADE arbiter error-history length (Table 7)
ADE_COMMITTEE_WINDOW_GRID = [20, 100]  # ADE committee window (Table 7)
ADE_FRACTION_GRID = [0.5, 1.0]  # ADE retained fraction (Table 7)
ADE_AGGREGATIONS = ["linear", "softmax"]  # ADE aggregation (Table 7)
ADE_CORRELATION = [False, True]  # ADE correlation reweighting off/on (Table 7)
ADE_TREES = 40  # random-forest arbiter trees; not specified in the paper
ADE_MAX_DEPTH = 5  # random-forest arbiter depth; not specified in the paper
ADE_MIN_LEAF = 10  # random-forest arbiter minimum leaf; not specified in the paper
CVAR_LEVELS = (0.05, 0.15)  # CVaR tail fractions (Section 5)

# ---------------------------------------------------------------- exp_1 sensitivity sweeps (Figure 2)
EXP1_MEMBERS = [2, 5, 10, 15, 20, 25, 30]  # panel (a) ensemble sizes m
EXP1_DRIFT = [0.0, 0.25, 0.5, 0.75, 1.0]  # panel (b) sigma_drift = s_drift
EXP1_TAU = [1, 2, 5, 10, 25]  # panel (c) fixed Adaptive Ridge window tau
EXP1_HISTORY = [50, 200, 1000, 3000]  # panel (d) pre-test observations
EXP1_METHODS = ["adaptive_ridge", "ridge_rolling", "rls", "ridge", "pa", "ewa_window",
                "mean", "best_member_hindsight"]  # eight methods of Appendix B.2

# ---------------------------------------------------------------- exp_2 scenario comparison (Figure 3)
EXP2_METHODS = ["adaptive_ridge", "mean", "best_member_val", "ewa_window", "hedge",
                "fixed_share", "pa", "rls", "ridge", "ridge_rolling", "ridge_discounted",
                "tree", "gbrt", "gate", "ade"]  # 15 deployable methods (Table 8)
EXP2_ORACLE = "best_member_hindsight"  # non-deployable reference

# ---------------------------------------------------------------- exp_3 grid diagnostic (Table 10)
EXP3_TAU_GRID = [1, 2, 3, 4, 5, 10, 15, 25]  # 8 windows (Table 10)

# ---------------------------------------------------------------- exp_4 limited history (Table 11)
EXP4_HISTORY = [50, 100, 200, 500, 1000, 2000]  # pre-test history H
EXP4_METHODS = ["adaptive_ridge", "ridge_rolling", "rls", "pa", "mean"]  # Table 11 columns

# ---------------------------------------------------------------- exp_5 correlated members (Table 12)
EXP5_CORRELATIONS = [0.0, 0.25, 0.5, 0.75, 0.9, 0.99]  # base-error correlation r
EXP5_METHODS = ["adaptive_ridge", "ridge_rolling", "rls", "pa", "mean"]  # Table 12 columns

# ---------------------------------------------------------------- exp_6 runtime (Tables 13-15)
EXP6_REPETITIONS = 7  # timed repetitions after one untimed warm-up (Appendix D)
EXP6_HISTORY_LARGE = 100000  # large pre-test history of the scaling study (Appendix D)
EXP6_SOLVER_N_PAPER = [100, 200, 400, 750, 1500, 3000]  # training sizes N (Table 14)
EXP6_SOLVER_TAU_PAPER = [2, 3, 5, 10, 15, 25]  # windows tau at N=3000 (Table 15)
EXP6_SOLVER_SEEDS_PAPER = 30  # seeds averaged in Tables 14-15
EXP6_SOLVER_RHO = 1e-2  # regularization of the timed convex programs; not specified in the paper
EXP6_SOLVER_N_RUN = [100, 200, 400, 750, 1500]  # executed sizes (reduced to fit the time limit)
EXP6_SOLVER_TAU_RUN = [2, 3, 5]  # executed windows (reduced to fit the time limit)
EXP6_SOLVER_SEEDS_RUN = 3  # executed seeds (reduced to fit the time limit)

# ---------------------------------------------------------------- real-world case studies (Section 6, Appendix C.1)
REAL_REG_GRID = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 2.0]  # ridge/Adaptive Ridge regularization, PA epsilon
REAL_TAU_GRID = list(range(1, 11))  # Adaptive Ridge and EWA windows 1..10
REAL_PA_C_GRID = [0.01, 0.1, 1.0, 10.0]  # PA-I C; the paper only states that C is tuned
SAFI_SPLIT = (0.5, 0.2, 0.3)  # train/val/test fractions (Section 6.1)
ENERGY_COUNTS = (4929, 1973, 2956)  # ensemble train/val/test observations (Section 6.2)
HURRICANE_SPLIT = (0.5, 0.2, 0.3)  # train/val/test fractions (Section 6.3)
HURRICANE_PAPER_MEMBERS = ["HURR_STAT_2016", "HURR_STAT_COMP_2016", "HURR_STAT_GRU_2016",
                           "HURR_STAT_TRANSFO_2016", "DSHP", "GFSO", "HWRF"]  # 7 members (Section 6.3)
HURRICANE_DELAY_ROWS = [4, 0]  # rows withheld from the error history: 4 = 24h lead at 6-hourly spacing (Section 6.3); 0 = plain row order
HURRICANE_BENCHMARKS = ["FSSE", "OFCL"]  # operational benchmarks evaluated as fixed series
