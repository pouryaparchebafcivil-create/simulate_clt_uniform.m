function [results, sim_info] = simulate_clt_uniform(varargin)
% SIMULATE_CLT_UNIFORM Vectorized CLT simulation for i.i.d. Uniform(a, b) sums.
%
%   [results, sim_info] = SIMULATE_CLT_UNIFORM()
%   [results, sim_info] = SIMULATE_CLT_UNIFORM('Name', Value, ...)
%
%   Simulates standardized sums Z_n = (sum_{k=1}^n X_k - n*mu) / (sigma*sqrt(n))
%   for i.i.d. X_k ~ Uniform(a, b) and evaluates convergence to N(0, 1) via
%   Freedman-Diaconis adaptive histogram PDFs, exact two-sided KS distance,
%   95% DKW bands, Uniform Berry-Esseen bounds, and centered higher moments.
%
%   AFFINE INVARIANCE & COUPLED PREFIX-SUM SAMPLING (CoupledPrefixSums):
%     Because Z_n is mathematically invariant to Uniform(a, b) location/scale,
%     accumulating centered standard Uniform draws:
%       S_centered = S_centered + sum(rand(stream, N, delta_n) - 0.5, 2)
%       Z_n        = S_centered * sqrt(12 / n)
%     eliminates an N x delta_n temporary array and prevents catastrophic
%     cancellation for shifted intervals (e.g. [1e9, 1e9 + 1]).
%     For the default SampleSizes = [4, 6, 8, 10], incremental prefix sums cut
%     RNG draws by 2.8x (28N -> 10N) and peak matrix RAM by 2.5x (N x 10 -> N x 4)
%     while preserving the exact marginal standardized Irwin-Hall distribution
%     for every individual n.
%
%   NAME-VALUE PARAMETERS:
%     'NumSamples'   - Positive integer scalar <= flintmax (default: 100000)
%     'SampleSizes'  - Non-empty vector of positive integers <= flintmax
%                      (default: [4, 6, 8, 10])
%     'UniformRange' - 2-element real finite vector [a, b] with b > a
%                      (default: [0, 1])
%     'Seed'         - Integer in [0, 2^32-1], 'shuffle', or [] to use the
%                      global RandStream unchanged (default: 42)
%     'PlotResults'  - Logical or 0/1 scalar; gates ECDF downsampling and
%                      figure creation (default: true)
%     'Verbose'      - Logical or 0/1 scalar; prints summary tables
%                      (default: true)
%
%   OUTPUTS:
%     results  - Struct containing MomentsTable, ConvergenceTable, lean per-n
%                cases (no O(N) vectors), and exact distribution parameters.
%     sim_info - Struct with Seed, Algorithm, NumSamples, SampleSizes,
%                UniformRange, CoupledPrefixSums, MinKS, MaxKS, ElapsedSec
%                (pure compute time), and FigureHandle (gobjects(0) if no plot).

    % --- Defensive R2016b-R2025b input parsing ---
    p = inputParser;
    p.FunctionName = 'simulate_clt_uniform';
    addParameter(p, 'NumSamples',   100000,        @validate_pos_int_scalar);
    addParameter(p, 'SampleSizes',  [4, 6, 8, 10], @validate_pos_int_vector);
    addParameter(p, 'UniformRange', [0, 1],        @validate_uniform_range);
    addParameter(p, 'Seed',         42,            @validate_seed);
    addParameter(p, 'PlotResults',  true,          @validate_flag);
    addParameter(p, 'Verbose',      true,          @validate_flag);
    parse(p, varargin{:});
    opts = p.Results;

    N = double(full(opts.NumSamples));
    n_values = unique(double(full(opts.SampleSizes(:).')), 'sorted');
    u_range = double(full(opts.UniformRange(:).'));
    a = u_range(1);
    b = u_range(2);
    plot_results = logical(double(full(opts.PlotResults)));
    verbose = logical(double(full(opts.Verbose)));

    % --- Isolated RandStream setup (never mutates global RNG unless Seed == []) ---
    if isempty(opts.Seed)
        stream = RandStream.getGlobalStream();
    elseif ischar(opts.Seed) || isstring(opts.Seed)
        stream = RandStream('mt19937ar', 'Seed', 'shuffle');
    else
        stream = RandStream('mt19937ar', 'Seed', double(full(opts.Seed)));
    end
    seed_used = stream.Seed;
    algo_used = stream.Type;

    % --- Pure compute timer (strictly excludes plotting and console output) ---
    t_compute_start = tic;

    num_n = numel(n_values);
    mu = 0.5 * (a + b);
    sigma = (b - a) / sqrt(12);
    be_const = 0.4748 * (3 * sqrt(3) / 4); % Shevtsova (2011) * E|X-mu|^3 / sigma^3

    % Hoisted empirical CDF ordinate vector and 95% DKW half-width
    F_emp = (1:N).' / N;
    dkw_halfwidth_95 = sqrt(log(40) / (2 * N));

    % Preallocate lean per-n result structs (no O(N) fields)
    template = struct( ...
        'n', 0, ...
        'mean', 0, ...
        'variance', 0, ...
        'std_dev', 0, ...
        'skewness', 0, ...
        'excess_kurt_emp', 0, ...
        'excess_kurt_exact', 0, ...
        'excess_kurt_abs_err', 0, ...
        'excess_kurt_rel_err_pct', 0, ...
        'support_bound', 0, ...
        'emp_support', [0, 0], ...
        'emp_max_abs_z', 0, ...
        'num_bins', 0, ...
        'edges', [], ...
        'bin_centers', [], ...
        'pdf_emp', [], ...
        'PDF_RMSE', 0, ...
        'PDF_MaxErr', 0, ...
        'PDF_L1Err', 0, ...
        'KS_Stat', 0, ...
        'BE_Bound', 0, ...
        'KS_to_BE_Ratio', 0, ...
        'z_sub', [], ...
        'F_sub', [], ...
        'cdf_err_sub', [] ...
    );
    cases = repmat(template, num_n, 1);

    % Preallocate column vectors for R2016b-safe summary tables
    case_labels       = cell(num_n, 1);
    col_n             = zeros(num_n, 1);
    col_mean          = zeros(num_n, 1);
    col_var           = zeros(num_n, 1);
    col_std           = zeros(num_n, 1);
    col_skew          = zeros(num_n, 1);
    col_kurt_emp      = zeros(num_n, 1);
    col_kurt_exact    = zeros(num_n, 1);
    col_kurt_abs_err  = zeros(num_n, 1);
    col_support_bound = zeros(num_n, 1);
    col_emp_max_abs_z = zeros(num_n, 1);
    col_num_bins      = zeros(num_n, 1);
    col_pdf_rmse      = zeros(num_n, 1);
    col_pdf_max_err   = zeros(num_n, 1);
    col_pdf_l1_err    = zeros(num_n, 1);
    col_ks_stat       = zeros(num_n, 1);
    col_dkw_eps95     = repmat(dkw_halfwidth_95, num_n, 1);
    col_be_bound      = zeros(num_n, 1);
    col_ks_be_ratio   = zeros(num_n, 1);

    % Affine-invariant centered incremental prefix sums over ascending n_values
    % (cancellation-free even for shifted intervals like [1e9, 1e9 + 1])
    S_centered = zeros(N, 1);
    prev_n = 0;

    for idx = 1:num_n
        n = n_values(idx);
        delta_n = n - prev_n;
        S_centered = S_centered + sum(rand(stream, N, delta_n) - 0.5, 2);
        prev_n = n;

        % Standardize and sort immediately (avoids holding both Z and Z_sorted)
        Z_sorted = sort(S_centered * sqrt(12 / n));

        % Toolbox-free centered empirical moments with degenerate guards
        mom = compute_centered_moments(Z_sorted);
        kurt_exact = -1.2 / n; % Exact Irwin-Hall excess kurtosis: -6 / (5n)
        kurt_abs_err = abs(mom.excess_kurt - kurt_exact);
        kurt_rel_err_pct = rel_error_pct(mom.excess_kurt, kurt_exact);

        % Exact bounded support [-sqrt(3n), +sqrt(3n)] vs. empirical extrema
        support_bound = sqrt(3 * n);
        emp_support = [Z_sorted(1), Z_sorted(end)];
        emp_max_abs_z = max(abs(emp_support));

        % Freedman-Diaconis adaptive histogram PDF and error metrics vs. N(0,1)
        edges = fd_bin_edges(Z_sorted);
        [pdf_emp, edges] = histcounts(Z_sorted, edges, 'Normalization', 'pdf');
        bin_centers = 0.5 * (edges(1:end-1) + edges(2:end));
        dz = diff(edges);
        pdf_diff = pdf_emp - stdnorm_pdf(bin_centers);

        pdf_rmse = sqrt(mean(pdf_diff .^ 2));
        pdf_max_err = max(abs(pdf_diff));
        pdf_l1_err = sum(abs(pdf_diff) .* dz);

        % Exact two-sided KS distance with zero extra O(N) arrays
        cdf_err = F_emp - stdnorm_cdf(Z_sorted);
        ks_stat = max(max(cdf_err), -min(cdf_err) + 1 / N);
        be_bound = be_const / sqrt(n);
        ks_be_ratio = ks_stat / be_bound;

        % Gate ECDF/residual downsampling behind PlotResults
        if plot_results
            [z_sub, F_sub, cdf_err_sub] = downsample_ecdf( ...
                Z_sorted, F_emp, cdf_err, 1500);
        else
            z_sub = [];
            F_sub = [];
            cdf_err_sub = [];
        end

        % Populate lean per-n struct
        cases(idx).n = n;
        cases(idx).mean = mom.mean;
        cases(idx).variance = mom.variance;
        cases(idx).std_dev = mom.std_dev;
        cases(idx).skewness = mom.skewness;
        cases(idx).excess_kurt_emp = mom.excess_kurt;
        cases(idx).excess_kurt_exact = kurt_exact;
        cases(idx).excess_kurt_abs_err = kurt_abs_err;
        cases(idx).excess_kurt_rel_err_pct = kurt_rel_err_pct;
        cases(idx).support_bound = support_bound;
        cases(idx).emp_support = emp_support;
        cases(idx).emp_max_abs_z = emp_max_abs_z;
        cases(idx).num_bins = numel(pdf_emp);
        cases(idx).edges = edges;
        cases(idx).bin_centers = bin_centers;
        cases(idx).pdf_emp = pdf_emp;
        cases(idx).PDF_RMSE = pdf_rmse;
        cases(idx).PDF_MaxErr = pdf_max_err;
        cases(idx).PDF_L1Err = pdf_l1_err;
        cases(idx).KS_Stat = ks_stat;
        cases(idx).BE_Bound = be_bound;
        cases(idx).KS_to_BE_Ratio = ks_be_ratio;
        cases(idx).z_sub = z_sub;
        cases(idx).F_sub = F_sub;
        cases(idx).cdf_err_sub = cdf_err_sub;

        % Populate table columns
        case_labels{idx}       = sprintf('n=%d', n);
        col_n(idx)             = n;
        col_mean(idx)          = mom.mean;
        col_var(idx)           = mom.variance;
        col_std(idx)           = mom.std_dev;
        col_skew(idx)          = mom.skewness;
        col_kurt_emp(idx)      = mom.excess_kurt;
        col_kurt_exact(idx)    = kurt_exact;
        col_kurt_abs_err(idx)  = kurt_abs_err;
        col_support_bound(idx) = support_bound;
        col_emp_max_abs_z(idx) = emp_max_abs_z;
        col_num_bins(idx)      = numel(pdf_emp);
        col_pdf_rmse(idx)      = pdf_rmse;
        col_pdf_max_err(idx)   = pdf_max_err;
        col_pdf_l1_err(idx)    = pdf_l1_err;
        col_ks_stat(idx)       = ks_stat;
        col_be_bound(idx)      = be_bound;
        col_ks_be_ratio(idx)   = ks_be_ratio;
    end

    % R2016b-safe summary tables with explicit category ordering
    case_cat = categorical(cellstr(case_labels), case_labels);
    col_kurt_rel_err_pct = rel_error_pct(col_kurt_emp, col_kurt_exact);

    MomentsTable = table( ...
        case_cat, col_mean, col_var, col_std, col_skew, ...
        col_kurt_emp, col_kurt_exact, col_kurt_abs_err, col_kurt_rel_err_pct, ...
        'VariableNames', { ...
            'Case', 'Mean', 'Variance', 'StdDev', 'Skewness', ...
            'ExcessKurt_Emp', 'ExcessKurt_Exact', 'ExcessKurt_AbsErr', ...
            'ExcessKurt_RelErrPct'});

    ConvergenceTable = table( ...
        case_cat, col_n, col_support_bound, col_emp_max_abs_z, col_num_bins, ...
        col_pdf_rmse, col_pdf_max_err, col_pdf_l1_err, col_ks_stat, ...
        col_dkw_eps95, col_be_bound, col_ks_be_ratio, ...
        'VariableNames', { ...
            'Case', 'n', 'SupportBound', 'EmpMaxAbsZ', 'NumBins', ...
            'PDF_RMSE', 'PDF_MaxErr', 'PDF_L1Err', 'KS_Stat', ...
            'DKW_Eps95', 'BE_Bound', 'KS_to_BE_Ratio'});

    t_compute = toc(t_compute_start);

    results = struct( ...
        'NumSamples', N, ...
        'SampleSizes', n_values, ...
        'UniformRange', [a, b], ...
        'mu', mu, ...
        'sigma', sigma, ...
        'DKW_HalfWidth_95', dkw_halfwidth_95, ...
        'cases', cases, ...
        'MomentsTable', MomentsTable, ...
        'ConvergenceTable', ConvergenceTable ...
    );

    sim_info = struct( ...
        'Seed', seed_used, ...
        'Algorithm', algo_used, ...
        'NumSamples', N, ...
        'SampleSizes', n_values, ...
        'UniformRange', [a, b], ...
        'CoupledPrefixSums', num_n > 1, ...
        'MinKS', min(col_ks_stat), ...
        'MaxKS', max(col_ks_stat), ...
        'ElapsedSec', t_compute, ...
        'FigureHandle', gobjects(0) ...
    );

    % --- Post-timing plotting and console reporting ---
    if plot_results
        sim_info.FigureHandle = plot_clt_results(results, sim_info);
    end

    if verbose
        fprintf('CLT Uniform([%g, %g]) | N = %d | Stream = %s (Seed = %u) | Compute = %.4f s\n', ...
            a, b, N, algo_used, seed_used, t_compute);
        disp(MomentsTable);
        disp(ConvergenceTable);
    end
end

%% --- Non-throwing inputParser validators (R2016b-R2025b safe) ---

function tf = validate_pos_int_scalar(x)
    tf = false;
    if ~isnumeric(x) || islogical(x) || ~isscalar(x) || ~isreal(x)
        return;
    end
    x = full(x);
    if isa(x, 'uint64')
        tf = (x >= uint64(1)) && (x <= uint64(9007199254740992));
    elseif isa(x, 'int64')
        tf = (x >= int64(1)) && (x <= int64(9007199254740992));
    else
        xd = double(x);
        tf = isfinite(xd) && (xd >= 1) && (xd <= flintmax('double')) && (floor(xd) == xd);
    end
end

function tf = validate_pos_int_vector(x)
    tf = false;
    if ~isnumeric(x) || islogical(x) || ~isvector(x) || isempty(x) || ~isreal(x)
        return;
    end
    x = full(x(:));
    if isa(x, 'uint64')
        tf = all(x >= uint64(1)) && all(x <= uint64(9007199254740992));
    elseif isa(x, 'int64')
        tf = all(x >= int64(1)) && all(x <= int64(9007199254740992));
    else
        xd = double(x);
        tf = all(isfinite(xd)) && all(xd >= 1) && ...
             all(xd <= flintmax('double')) && all(floor(xd) == xd);
    end
end

function tf = validate_uniform_range(x)
    tf = false;
    if ~isnumeric(x) || islogical(x) || ~isvector(x) || numel(x) ~= 2 || ~isreal(x)
        return;
    end
    xd = double(full(x(:)));
    tf = all(isfinite(xd)) && (xd(2) > xd(1));
end

function tf = validate_seed(x)
    tf = false;
    if isnumeric(x) && ~islogical(x) && isempty(x)
        tf = true;
        return;
    end
    if ischar(x) && isrow(x)
        tf = strcmpi(x, 'shuffle');
        return;
    end
    if isstring(x) && isscalar(x) && ~ismissing(x)
        tf = strcmpi(char(x), 'shuffle');
        return;
    end
    if ~isnumeric(x) || islogical(x) || ~isscalar(x) || ~isreal(x)
        return;
    end
    x = full(x);
    if isa(x, 'uint64')
        tf = (x <= uint64(4294967295));
    elseif isa(x, 'int64')
        tf = (x >= int64(0)) && (x <= int64(4294967295));
    else
        xd = double(x);
        tf = isfinite(xd) && (xd >= 0) && (xd <= 4294967295) && (floor(xd) == xd);
    end
end

function tf = validate_flag(x)
    tf = false;
    if islogical(x) && isscalar(x)
        tf = true;
        return;
    end
    if isnumeric(x) && isscalar(x) && isreal(x)
        xd = double(full(x));
        tf = isfinite(xd) && (xd == 0 || xd == 1);
    end
end

%% --- Core statistical & numerical helpers ---

function mom = compute_centered_moments(Z_sorted)
% COMPUTE_CENTERED_MOMENTS Toolbox-free empirical moments with degenerate guards.
    N = numel(Z_sorted);
    m1 = mean(Z_sorted);
    d = Z_sorted - m1;
    m2 = mean(d .^ 2);

    if N <= 1
        var_unbiased = NaN;
        std_unbiased = NaN;
        skew = NaN;
        excess_kurt = NaN;
    else
        var_unbiased = sum(d .^ 2) / (N - 1);
        std_unbiased = sqrt(var_unbiased);
        if m2 <= 0
            skew = NaN;
            excess_kurt = NaN;
        else
            m3 = mean(d .^ 3);
            m4 = mean(d .^ 4);
            skew = m3 / (m2 ^ 1.5);
            excess_kurt = m4 / (m2 ^ 2) - 3;
        end
    end

    mom = struct( ...
        'mean', m1, ...
        'variance', var_unbiased, ...
        'std_dev', std_unbiased, ...
        'skewness', skew, ...
        'excess_kurt', excess_kurt ...
    );
end

function pct = rel_error_pct(emp, exact)
% REL_ERROR_PCT Zero-safe percentage relative error (NaN where exact == 0).
    pct = NaN(size(emp));
    valid = isfinite(emp) & isfinite(exact) & (exact ~= 0);
    pct(valid) = 100 * abs(emp(valid) - exact(valid)) ./ abs(exact(valid));
end

function p = stdnorm_pdf(z)
% STDNORM_PDF Exact Standard Normal PDF without Statistics Toolbox.
    p = (1 / sqrt(2 * pi)) * exp(-0.5 * (z .^ 2));
end

function F = stdnorm_cdf(z)
% STDNORM_CDF Left-tail accurate Standard Normal CDF via erfc.
    F = 0.5 * erfc(-z ./ sqrt(2));
end

function q = sorted_quantile(z_sorted, p)
% SORTED_QUANTILE Linear-interpolated quantile from an already-sorted vector.
    N = numel(z_sorted);
    if N == 1
        q = z_sorted(1);
        return;
    end
    pos = 1 + p * (N - 1);
    lo = floor(pos);
    hi = ceil(pos);
    q = z_sorted(lo) + (pos - lo) * (z_sorted(hi) - z_sorted(lo));
end

function edges = fd_bin_edges(Z_sorted)
% FD_BIN_EDGES Toolbox-free Freedman-Diaconis bin edges clamped to [10, 200].
    N = numel(Z_sorted);
    z_min = Z_sorted(1);
    z_max = Z_sorted(end);

    if N <= 1 || z_max == z_min
        edges = linspace(z_min - 0.5, z_max + 0.5, 11);
        return;
    end

    iqr_val = sorted_quantile(Z_sorted, 0.75) - sorted_quantile(Z_sorted, 0.25);
    if iqr_val > 0
        h = 2 * iqr_val * (N ^ (-1 / 3));
    else
        % Scott's rule fallback when IQR == 0
        h = 3.49 * std(Z_sorted) * (N ^ (-1 / 3));
    end

    if h > 0
        num_bins = ceil((z_max - z_min) / h);
    else
        num_bins = 10;
    end

    num_bins = min(200, max(10, num_bins));
    edges = linspace(z_min, z_max, num_bins + 1);
end

function [z_sub, F_sub, cdf_err_sub] = downsample_ecdf(Z_sorted, F_emp, cdf_err, max_pts)
% DOWNSAMPLE_ECDF Peak-preserving downsampling for ECDF and CDF-residual curves.
    N = numel(Z_sorted);
    if N <= max_pts
        z_sub = Z_sorted;
        F_sub = F_emp;
        cdf_err_sub = cdf_err;
        return;
    end

    idx_lin = round(linspace(1, N, max_pts - 1));
    [~, idx_peak] = max(abs(cdf_err));
    idx_keep = unique([1, idx_lin, idx_peak, N]);

    z_sub = Z_sorted(idx_keep);
    F_sub = F_emp(idx_keep);
    cdf_err_sub = cdf_err(idx_keep);
end

%% --- Unified 2x2 comparative CLT diagnostic figure (R2016b-R2025b safe) ---

function fig = plot_clt_results(results, sim_info)
    num_n = numel(results.cases);
    colors = lines(max(num_n, 1));
    x_lim = [-4.5, 4.5];
    x_grid = linspace(x_lim(1), x_lim(2), 500);
    norm_pdf = stdnorm_pdf(x_grid);
    norm_cdf = stdnorm_cdf(x_grid);
    eps95 = results.DKW_HalfWidth_95;

    fig = figure('Color', 'w', 'Name', 'CLT Uniform Convergence Diagnostics', ...
                 'Units', 'normalized', 'Position', [0.06, 0.06, 0.86, 0.84]);

    % Store non-handle metadata only (avoids self-referential handle cycle)
    if isfield(sim_info, 'FigureHandle')
        fig.UserData = rmfield(sim_info, 'FigureHandle');
    else
        fig.UserData = sim_info;
    end

    % --- Top-Left: Overlaid Empirical FD PDF step profiles vs. N(0,1) ---
    subplot(2, 2, 1);
    hold on;
    for idx = 1:num_n
        c = results.cases(idx);
        stairs([c.edges(1:end-1), c.edges(end)], [c.pdf_emp, 0], ...
               'Color', colors(idx, :), 'LineWidth', 1.35, ...
               'DisplayName', sprintf('n = %d (RMSE=%.4f)', c.n, c.PDF_RMSE));
    end
    plot(x_grid, norm_pdf, 'k-', 'LineWidth', 2.0, ...
         'DisplayName', 'N(0,1) \phi(z)');
    hold off;
    xlim(x_lim);
    grid on;
    box on;
    xlabel('Standardized z');
    ylabel('Probability Density');
    title('Empirical FD PDF Profiles vs. Standard Normal \phi(z)');
    legend('Location', 'northeast');

    % --- Top-Right: Overlaid anchored step ECDFs + 95% DKW band vs. Phi(z) ---
    subplot(2, 2, 2);
    hold on;
    dkw_hi = min(1, norm_cdf + eps95);
    dkw_lo = max(0, norm_cdf - eps95);
    fill([x_grid, fliplr(x_grid)], [dkw_hi, fliplr(dkw_lo)], ...
         [0.82, 0.86, 0.93], 'EdgeColor', 'none', 'FaceAlpha', 0.45, ...
         'DisplayName', sprintf('95%% DKW Band (\\pm%.4f)', eps95));
    for idx = 1:num_n
        c = results.cases(idx);
        z_anchor = [min(x_lim(1), c.z_sub(1)); c.z_sub(:); max(x_lim(2), c.z_sub(end))];
        F_anchor = [0; c.F_sub(:); 1];
        stairs(z_anchor, F_anchor, 'Color', colors(idx, :), 'LineWidth', 1.35, ...
               'DisplayName', sprintf('n = %d (KS=%.4f)', c.n, c.KS_Stat));
    end
    plot(x_grid, norm_cdf, 'k--', 'LineWidth', 1.8, ...
         'DisplayName', 'N(0,1) \Phi(z)');
    hold off;
    xlim(x_lim);
    ylim([0, 1]);
    grid on;
    box on;
    xlabel('Standardized z');
    ylabel('Cumulative Probability');
    title('Empirical CDFs vs. Standard Normal \Phi(z)');
    legend('Location', 'southeast');

    % --- Bottom-Left: Overlaid CDF Residuals with +/- eps_DKW 95% band ---
    subplot(2, 2, 3);
    hold on;
    fill([x_lim(1), x_lim(2), x_lim(2), x_lim(1)], ...
         [eps95, eps95, -eps95, -eps95], ...
         [0.93, 0.84, 0.84], 'EdgeColor', 'none', 'FaceAlpha', 0.45, ...
         'DisplayName', sprintf('\\pm\\epsilon_{DKW,95} (\\pm%.4f)', eps95));
    plot(x_lim, [0, 0], 'k:', 'LineWidth', 1.0, 'HandleVisibility', 'off');
    for idx = 1:num_n
        c = results.cases(idx);
        if numel(c.z_sub) == 1
            mkr = 'o';
        else
            mkr = 'none';
        end
        plot(c.z_sub, c.cdf_err_sub, 'Color', colors(idx, :), ...
             'LineWidth', 1.35, 'Marker', mkr, ...
             'DisplayName', sprintf('n = %d', c.n));
    end
    hold off;
    xlim(x_lim);
    grid on;
    box on;
    xlabel('Standardized z');
    ylabel('F_n(z) - \Phi(z)');
    title('CDF Residuals F_n(z) - \Phi(z) with 95% DKW Band');
    legend('Location', 'best');

    % --- Bottom-Right: CLT Convergence Rates (Excess Kurtosis & KS vs. BE) ---
    ax = subplot(2, 2, 4);
    n_vec      = results.ConvergenceTable.n;
    kurt_emp   = results.MomentsTable.ExcessKurt_Emp;
    kurt_exact = results.MomentsTable.ExcessKurt_Exact;
    ks_vec     = results.ConvergenceTable.KS_Stat;
    be_vec     = results.ConvergenceTable.BE_Bound;

    if num_n == 1
        x_rate_lim = [max(0, n_vec(1) - 1), n_vec(1) + 1];
    else
        pad = 0.08 * (n_vec(end) - n_vec(1));
        x_rate_lim = [n_vec(1) - pad, n_vec(end) + pad];
    end

    yyaxis(ax, 'left');
    hold(ax, 'on');
    plot(ax, n_vec, kurt_exact, 'b--s', 'LineWidth', 1.4, 'MarkerSize', 6, ...
         'DisplayName', 'Exact Excess Kurt (-1.2/n)');
    if any(isfinite(kurt_emp))
        plot(ax, n_vec, kurt_emp, 'b-o', 'LineWidth', 1.6, ...
             'MarkerFaceColor', 'b', 'MarkerSize', 5, ...
             'DisplayName', 'Emp Excess Kurt');
    end
    plot(ax, x_rate_lim, [0, 0], ':', 'Color', [0.45, 0.45, 0.75], ...
         'LineWidth', 0.9, 'HandleVisibility', 'off');
    ylabel(ax, 'Excess Kurtosis (O(1/n) \rightarrow 0)');

    yyaxis(ax, 'right');
    hold(ax, 'on');
    plot(ax, n_vec, be_vec, 'r--^', 'LineWidth', 1.4, 'MarkerSize', 6, ...
         'DisplayName', 'General Berry-Esseen Upper Bound (O(n^{-1/2}))');
    plot(ax, n_vec, ks_vec, 'r-d', 'LineWidth', 1.6, ...
         'MarkerFaceColor', 'r', 'MarkerSize', 5, ...
         'DisplayName', 'Empirical KS Distance');
    ylabel(ax, 'KS Distance & Berry-Esseen Upper Bound');
    yl_r = ylim(ax);
    ylim(ax, [0, max(yl_r(2), eps)]);

    xlim(ax, x_rate_lim);
    set(ax, 'XTick', n_vec);
    grid(ax, 'on');
    box(ax, 'on');
    xlabel(ax, 'Sample Size n');
    title(ax, 'CLT Convergence Rates: Kurtosis O(1/n) & KS vs. Berry-Esseen');
    legend(ax, 'Location', 'best');

    % R2018b+ super-title guarded for R2016b-R2018a compatibility
    sup_title = sprintf('CLT Convergence for Uniform([%g, %g]) | N = %d | Stream: %s (Seed %u)', ...
        results.UniformRange(1), results.UniformRange(2), results.NumSamples, ...
        sim_info.Algorithm, sim_info.Seed);
    if ~isempty(which('sgtitle'))
        sgtitle(sup_title, 'FontWeight', 'bold');
    end
end
