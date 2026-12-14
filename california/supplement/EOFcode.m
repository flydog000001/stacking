
clear; close all; clc;

%% ===================== 1. User-configurable parameters =====================
params.method.use_covariance_matrix = false;  
params.method.detrend = true;                 
params.method.deseasonalize = true;           
params.method.spatial_weighting = true;       
params.method.effective_dof_correction = true;
params.method.multiple_comparison = 'FDR';    
params.method.n_bootstrap = 1000;            
params.method.n_lag_test = 6;                 

%% ===================== 2. Load data =====================
gwFile = 'CaliforniaEvapo.xlsx';
gwTable = readtable(gwFile, 'VariableNamingRule', 'preserve');

gwStations = string(gwTable.station_id);
lon = gwTable.longitude;
lat = gwTable.latitude;
gwData = table2array(gwTable(:, 4:end));
gwMonths = datetime(gwTable.Properties.VariableNames(4:end), 'InputFormat', 'yyyy-MM');

resFile = 'monthly_residual_data.csv';
resTable = readtable(resFile);
resMonths = resTable.YearMonth;
resVarNames = string(resTable.Properties.VariableNames(2:end));
resData = table2array(resTable(:, 2:end))'; 

fprintf('Original data: groundwater, %d stations x %d months; residuals, %d stations x %d months\n', ...
    size(gwData,1), size(gwData,2), size(resData,1), size(resData,2));

%% ===================== 3. Align stations and time periods =====================
[commonStations, idxGW, idxRes] = intersect(gwStations, resVarNames, 'stable');
fprintf('Number of common stations: %d\n', length(commonStations));

gwDataMatched = gwData(idxGW, :);
resDataMatched = resData(idxRes, :);
lonMatched = lon(idxGW);
latMatched = lat(idxGW);

[commonMonths, idxGWMon, idxResMon] = intersect(gwMonths, resMonths, 'stable');
fprintf('Number of common months: %d\n', length(commonMonths));

gwAligned = gwDataMatched(:, idxGWMon);
resAligned = resDataMatched(:, idxResMon);
t = commonMonths;
n_station = size(gwAligned,1);
n_time = size(gwAligned,2);

gwAligned = fillmissing(gwAligned, 'movmean', 6, 2);
resAligned = fillmissing(resAligned, 'movmean', 6, 2);

%% ===================== 4. Detrend and deseasonalize =====================
if params.method.detrend
    for i = 1:n_station
        gwAligned(i,:) = detrend(gwAligned(i,:));
        resAligned(i,:) = detrend(resAligned(i,:));
    end
    fprintf('Linear detrending completed for all stations\n');
end

if params.method.deseasonalize
    month_idx = month(t);
    for i = 1:n_station
        monthly_mean = arrayfun(@(m) mean(gwAligned(i, month_idx==m)), 1:12);
        gwAligned(i,:) = gwAligned(i,:) - monthly_mean(month_idx);

        monthly_mean_res = arrayfun(@(m) mean(resAligned(i, month_idx==m)), 1:12);
        resAligned(i,:) = resAligned(i,:) - monthly_mean_res(month_idx);
    end
    fprintf('Seasonal signal removal completed for all stations\n');
end

%% ===================== 5. Spatial weighting =====================
if params.method.spatial_weighting
    pts = [lonMatched(:), latMatched(:)];

    bad = any(~isfinite(pts), 2);
    if any(bad)
        pts(bad, :) = repmat(median(pts(~bad, :), 1), sum(bad), 1);
        warning('Non-finite coordinates at %d stations were replaced with median coordinates', sum(bad));
    end

    rng(0);
    pts = pts + randn(size(pts)) * 1e-6;

    area_weight = zeros(n_station, 1);
    try
        [V, C] = voronoin(pts);              
        for i = 1:n_station
            if i > numel(C), break; end      
            v_idx = C{i};
            if isempty(v_idx), continue; end
            v_idx(v_idx == 1) = [];          
            if numel(v_idx) >= 3
                v = V(v_idx, :);
                if all(isfinite(v(:)))
                    area_weight(i) = polyarea(v(:,1), v(:,2));
                end
            end
        end
    catch ME
        warning('Voronoi weighting failed (%s); falling back to equal weights', 'ME.message');
        area_weight = ones(n_station, 1);
    end

    valid = area_weight > 0 & isfinite(area_weight);
    if any(~valid)
        if any(valid)
            area_weight(~valid) = median(area_weight(valid));
        else
            area_weight(:) = 1;
        end
    end
    area_weight = area_weight / sum(area_weight);

    gwAligned  = gwAligned  .* sqrt(area_weight);
    resAligned = resAligned .* sqrt(area_weight);
    fprintf('Spatial weighting completed (Voronoi area weights, %d stations)\n', n_station);
end

%% ===================== 6. Standardization and EOF decomposition =====================
gwStd = (gwAligned - mean(gwAligned, 2, 'omitnan')) ./ std(gwAligned, 0, 2, 'omitnan');
resStd = (resAligned - mean(resAligned, 2, 'omitnan')) ./ std(resAligned, 0, 2, 'omitnan');
gwStd(isnan(gwStd)) = 0;
resStd(isnan(resStd)) = 0;

if ~params.method.use_covariance_matrix
    cov_gw = gwStd * gwStd' / (n_time - 1);
    cov_res = resStd * resStd' / (n_time - 1);
    fprintf('EOF decomposition uses the correlation matrix; differences in variable scales have been removed\n');
else
    gw_center = gwAligned - mean(gwAligned, 2);
    res_center = resAligned - mean(resAligned, 2);
    cov_gw = gw_center * gw_center' / (n_time - 1);
    cov_res = res_center * res_center' / (n_time - 1);
    fprintf('EOF decomposition uses the covariance matrix; original scale information is retained\n');
end

[U_gw, S_gw, V_gw] = svd(gwStd - mean(gwStd,2), 'econ');
[U_res, S_res, V_res] = svd(resStd - mean(resStd,2), 'econ');

eof_gw = U_gw(:,1:3); eof_res = U_res(:,1:3);
pc_gw = (S_gw * V_gw')'; pc_gw = pc_gw(:,1:3);
pc_res = (S_res * V_res')'; pc_res = pc_res(:,1:3);

var_gw = diag(S_gw).^2 / sum(diag(S_gw).^2) * 100;
var_res = diag(S_res).^2 / sum(diag(S_res).^2) * 100;

fprintf('\nExplained variance: groundwater EOF1=%.1f%% EOF2=%.1f%% EOF3=%.1f%%\n', var_gw(1),var_gw(2),var_gw(3));
fprintf('Explained variance: residuals EOF1=%.1f%% EOF2=%.1f%% EOF3=%.1f%%\n', var_res(1),var_res(2),var_res(3));

%% ===================== 7. Mode matching =====================
for k = 1:3
    r1 = corr(eof_gw(:,k), eof_res(:,k), 'rows','complete');
    r2 = corr(-eof_gw(:,k), eof_res(:,k), 'rows','complete');
    if abs(r2) > abs(r1)
        eof_gw(:,k) = -eof_gw(:,k);
        pc_gw(:,k) = -pc_gw(:,k);
        fprintf('Sign of mode %d reversed to match spatial patterns\n',k);
    end
end

%% ===================== 8. Bootstrap estimation of mode uncertainty =====================
fprintf('\nStarting bootstrap estimation of mode uncertainty (%d resamples)...\n', params.method.n_bootstrap);
eof_gw_boot = zeros(n_station, 3, params.method.n_bootstrap);
eof_res_boot = zeros(n_station, 3, params.method.n_bootstrap);
rng(1);   
for b = 1:params.method.n_bootstrap
    idx_rand = randi(n_time, n_time, 1);
    gw_boot = gwStd(:, idx_rand);
    res_boot = resStd(:, idx_rand);

    [U_boot_gw, ~, ~] = svd(gw_boot - mean(gw_boot,2), 'econ');
    [U_boot_res, ~, ~] = svd(res_boot - mean(res_boot,2), 'econ');

    eof_gw_boot(:,:,b) = U_boot_gw(:,1:3);
    eof_res_boot(:,:,b) = U_boot_res(:,1:3);

    for k = 1:3
        if corr(eof_gw_boot(:,k,b), eof_gw(:,k)) < 0
            eof_gw_boot(:,k,b) = -eof_gw_boot(:,k,b);
        end
        if corr(eof_res_boot(:,k,b), eof_res(:,k)) < 0
            eof_res_boot(:,k,b) = -eof_res_boot(:,k,b);
        end
    end
end

eof_gw_ci  = prctile(eof_gw_boot,  [2.5 97.5], 3);
eof_res_ci = prctile(eof_res_boot, [2.5 97.5], 3);
fprintf('Mode uncertainty estimation completed; 95%% spatial confidence intervals obtained\n');

%% ===================== 9. Adjusted significance tests for correlations =====================
% 9.1 Effective degrees of freedom (Bretherton et al., 1999)
r1_gw  = arrayfun(@(k) corr(pc_gw(1:end-1,k),  pc_gw(2:end,k)),  1:3);
r1_res = arrayfun(@(k) corr(pc_res(1:end-1,k), pc_res(2:end,k)), 1:3);
neff_gw  = n_time * (1 - r1_gw)  ./ (1 + r1_gw);
neff_res = n_time * (1 - r1_res) ./ (1 + r1_res);
neff_gw  = max(neff_gw,  5);
neff_res = max(neff_res, 5);

% 9.2 Spatial and temporal correlations and unadjusted p-values
rho_spatial = zeros(3,1); p_spatial_raw = zeros(3,1);
rho_time    = zeros(3,1); p_time_raw    = zeros(3,1);

for k = 1:3
    rho_spatial(k) = corr(eof_gw(:,k), eof_res(:,k), 'rows','complete');
    p_spatial_raw(k) = 2 * tcdf(-abs(rho_spatial(k)) * sqrt((n_station-2)/(1-rho_spatial(k)^2)), n_station-2);
    p_spatial_raw(k) = min(p_spatial_raw(k), 1);

    rho_time(k) = corr(pc_gw(:,k), pc_res(:,k), 'rows','complete');
    df_eff = max(min(neff_gw(k), neff_res(k)), 3);
    p_time_raw(k) = 2 * tcdf(-abs(rho_time(k)) * sqrt((df_eff-2)/(1-rho_time(k)^2)), df_eff-2);
    p_time_raw(k) = min(p_time_raw(k), 1);
end

% 9.3 Multiple-comparison correction
all_p = [p_spatial_raw; p_time_raw];   
if strcmp(params.method.multiple_comparison, 'FDR')
    [~, p_adj_all] = fdr_bh_local(all_p, 0.05);
else
    p_adj_all = min(all_p * numel(all_p), 1);  
end
p_spatial_corrected = p_adj_all(1:3);
p_time_corrected    = p_adj_all(4:6);

fprintf('\nAdjusted significance results:\n');
for k = 1:3
    fprintf('EOF%d spatial correlation r=%.3f, p_adj=%.4f | PC%d temporal correlation r=%.3f, p_adj=%.4f\n', ...
        k, rho_spatial(k), p_spatial_corrected(k), k, rho_time(k), p_time_corrected(k));
end

%% ===================== 10. Lagged correlation analysis =====================
fprintf('\nStarting lagged correlation analysis with a maximum lag of %d months...\n', params.method.n_lag_test);
lag_corr = zeros(3, 2*params.method.n_lag_test+1);
lags = -params.method.n_lag_test:params.method.n_lag_test;
for k = 1:3
    for lag = lags
        col = lag + params.method.n_lag_test + 1;
        if lag < 0
            lag_corr(k, col) = corr(pc_gw(1:end+lag,k), pc_res(1-lag:end,k));
        elseif lag > 0
            lag_corr(k, col) = corr(pc_gw(1+lag:end,k), pc_res(1:end-lag,k));
        else
            lag_corr(k, col) = rho_time(k);
        end
    end
    [max_r, max_idx] = max(abs(lag_corr(k,:)));
    fprintf('PC%d maximum absolute lagged correlation |r|=%.3f at a lag of %d months\n', k, max_r, lags(max_idx));
end

%% ===================== 11. Plotting =====================
% Figure 1: Comparison of spatial modes
figure('Position', [100, 100, 1800, 800]);
for k = 1:3
    subplot(2,3,k);
    scatter(lonMatched, latMatched, 80, eof_gw(:,k), 'filled', 'MarkerEdgeColor','k');
    colormap(jet); colorbar;
    title(sprintf('Groundwater EOF%d (%.1f%%, r=%.3f, p_{adj}=%.3f)', ...
        k, var_gw(k), rho_spatial(k), p_spatial_corrected(k)));
    xlabel('Longitude (°E)'); ylabel('Latitude (°N)'); grid on; axis equal;

    subplot(2,3,k+3);
    scatter(lonMatched, latMatched, 80, eof_res(:,k), 'filled', 'MarkerEdgeColor','k');
    colormap(jet); colorbar;
    title(sprintf('Residual EOF%d (%.1f%%, r=%.3f, p_{adj}=%.3f)', ...
        k, var_res(k), rho_spatial(k), p_spatial_corrected(k)));
    xlabel('Longitude (°E)'); ylabel('Latitude (°N)'); grid on; axis equal;
end
sgtitle('Spatial Modes Comparison (Detrended, Deseasonalized, 95% CI from Bootstrap)');

% Figure 2: Comparison of principal component time series
figure('Position', [100, 100, 1800, 400]);
for k = 1:3
    subplot(1,3,k);
    plot(t, pc_gw(:,k), 'b-', 'LineWidth',1.5); hold on;
    plot(t, pc_res(:,k), 'r-', 'LineWidth',1.5);
    xlabel('Time'); ylabel('PC Value');
    title(sprintf('PC%d (r=%.3f, p_{adj}=%.4f)', k, rho_time(k), p_time_corrected(k)));
    grid on; legend('Groundwater','Residual','Location','best');
    ax = gca; ax.XAxis.TickLabelFormat = 'yyyy-MM'; ax.XTickLabelRotation = 30;
end
sgtitle('Principal Component Time Series Comparison (Temporal Dependence Corrected)');

% Figure 3: Lagged correlation plot
figure('Position', [100,100,800,400]);
plot(lags, lag_corr', 'LineWidth',1.5); grid on;
xlabel('Lag (Months)'); ylabel('Correlation Coefficient');
legend('PC1','PC2','PC3'); title('Lagged Correlation Between PCs');
yline(0, 'k--');

save('EOF_results_full.mat');
fprintf('\nAll analyses completed and all results saved\n');

%% ===================== 12. Local FDR-BH function =====================
function [h, adj_p] = fdr_bh_local(p, q)
if nargin < 2, q = 0.05; end
p = p(:); m = numel(p);
[p_sorted, idx] = sort(p);

thresh = (1:m)'/m * q;
below  = p_sorted <= thresh;
if any(below)
    kmax = find(below, 1, 'last');
    h_sorted = false(m,1); h_sorted(1:kmax) = true;
else
    h_sorted = false(m,1);
end

adj_sorted = p_sorted .* m ./ (1:m)';
adj_sorted = min(adj_sorted, 1);
adj_sorted = flipud(cummin(flipud(adj_sorted)));   

adj_p = zeros(m,1); h = false(m,1);
adj_p(idx) = adj_sorted; h(idx) = h_sorted;
end
