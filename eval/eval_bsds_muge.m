% BSDS500 multi-granularity (MuGE best-matching) evaluation.
%
% = eval_mc_muge.m 的 BSDS500 版:输入 demo.py(BSDS test, multi-granularity on)
% 输出的 predict-view,含 11 个粒度子目录 0/ 0.1/ ... 1.0/,每个子目录下有 mat/(200 张,
% 与 BSDS GT 同名;demo.py BSDS 分支的 +1 偏移约定与 definite 一致,评估链同样处理)。
%
% Flow(与 eval_mc_muge.m 逐字同款,仅数据集参数换成 eval_bsds.m 的 BSDS 口径):
%   Section 1  逐粒度 NMS —— 与 eval_bsds.m 完全同参(convTri 1 / 方向 convTri 4 /
%              edgesNmsMex(1,5,1.01,4)),结果写 <alpha>/nms/*.png(有缓存,数目齐则跳过)
%   Section 2  逐粒度 edgesEvalDir —— 单粒度 ODS/OIS/AP,同时落 <alpha>/nms-eval/*_ev1.txt
%              (逐图逐阈值 cnt/sum),thin=1 / parfor / maxDist=0.0075(BSDS 口径)
%   Section 3  MuGE best-matching 聚合(eval_muge_best/best_ods_ois.py 的 MATLAB 移植):
%              逐图逐阈值在 M 个粒度里选 F 最高者,累计其 cnt/sum 网格;
%              ODS = 总曲线最优阈值,OIS = 逐图在最优阈值处,AP = 工具箱约定(不补端点)。
%
% 注意:
%   * 若 demo 重跑进了同一目录(预测已更新),须 force=true,否则 edgesEvalDir
%     会复用旧 _ev1.txt。
%   * 运行量 ≈ 11 次 NMS + 11 次常规 BSDS 评估(200 张/档),比单次 eval_bsds.m 慢一个数量级。
%   * 口径:用户以这套工具箱原始输出为标准(2026-08-27),AP 不做端点修正、不加相关注释;
%     definite(融合输出)单档请用 eval_bsds.m,本脚本只管 11 档粒度协议。

data_dir = 'E:/LoSAGE/output/sauge/8.22/predict-view';
gtDir    = 'E:/DATA/BSR/BSDS500/data/groundTruth/test';

addpath(genpath('./edges'));
addpath(genpath('./toolbox.badacost.public'));

force = false;  % true = 先删各粒度 nms-eval 强制重算(demo 重跑后必须)

% ---- 发现粒度子目录(数字目录名,排除 png/mat/nms 等) ----
dd = dir(data_dir);
alpha_names = {};
alpha_vals = [];
skip = {'.', '..', 'png', 'mat', 'nms', 'nms-eval', 'best_ods_0.1'};
for k = 1:numel(dd)
    nm = dd(k).name;
    if dd(k).isdir && ~ismember(nm, skip)
        v = str2double(nm);
        if ~isnan(v)
            alpha_names{end+1} = nm; %#ok<AGROW>
            alpha_vals(end+1) = v;   %#ok<AGROW>
        end
    end
end
[~, ord] = sort(alpha_vals);
alpha_names = alpha_names(ord);
M = numel(alpha_names);
fprintf('Found %d granularity levels:', M);
fprintf(' %s', alpha_names{:});
fprintf('\n');
assert(M >= 2, 'No numeric granularity directories found, please check whether data_dir is the predict-view level');

% ================= Section 1 + 2: NMS + 单粒度评估 =================
per_ods = zeros(M, 1); per_ois = zeros(M, 1); per_AP = zeros(M, 1);
for a = 1:M
    adir = fullfile(data_dir, alpha_names{a});
    mat_dir = fullfile(adir, 'mat');
    nms_dir = fullfile(adir, 'nms');
    if ~exist(nms_dir, 'dir'), mkdir(nms_dir); end

    files = dir(fullfile(mat_dir, '*.mat'));
    done = dir(fullfile(nms_dir, '*.png'));
    if numel(files) ~= numel(done)
        fprintf('[alpha=%s] NMS on %d files\n', alpha_names{a}, numel(files));
        for i = 1:numel(files)
            matObj = matfile(fullfile(mat_dir, files(i).name));
            varlist = who(matObj);
            x = matObj.(char(varlist));
            E = convTri(single(x), 1);
            [Ox, Oy] = gradient2(convTri(E, 4));
            [Oxx, ~] = gradient2(Ox); [Oxy, Oyy] = gradient2(Oy);
            O = mod(atan(Oyy .* sign(-Oxy) ./ (Oxx + 1e-5)), pi);
            E = edgesNmsMex(E, O, 1, 5, 1.01, 4);
            imwrite(uint8(E * 255), fullfile(nms_dir, [files(i).name(1:end-4), '.png']));
        end
    else
        fprintf('[alpha=%s] NMS already done (%d), skipping\n', alpha_names{a}, numel(done));
    end

    eval_dir = fullfile(adir, 'nms-eval');
    if force && exist(eval_dir, 'dir'), rmdir(eval_dir, 's'); end

    [per_ods(a), ~, ~, ~, per_ois(a), ~, ~, per_AP(a)] = edgesEvalDir( ...
        'resDir', nms_dir, 'gtDir', gtDir, 'thin', 1, ...
        'pDistr', {{'type', 'parfor'}}, 'maxDist', 0.0075);
    fprintf('[alpha=%s]  ODS = %.4f  OIS = %.4f  AP = %.4f\n', ...
        alpha_names{a}, per_ods(a), per_ois(a), per_AP(a));
end

% ================= Section 3: MuGE best-matching 聚合 =================
% 与 eval_mc_muge.m 逐字同款:_ev1.txt 5 列 [T cntR sumR cntP sumP];
% 逐图逐阈值取 M 个粒度中 F 的 argmax,累计被选中网格的 cnt/sum。
ids = dir(fullfile(gtDir, '*.mat'));
n = numel(ids);
fprintf('\nBest-matching aggregation over %d GT images...\n', n);
% 用第一个 eval 文件预分配([] + Nx1 在隐式扩展下会报错)
I0 = dlmread(fullfile(data_dir, alpha_names{1}, 'nms-eval', ...
    [ids(1).name(1:end-4) '_ev1.txt']));
cntR_all = zeros(size(I0, 1), 1); sumR_all = zeros(size(I0, 1), 1);
cntP_all = zeros(size(I0, 1), 1); sumP_all = zeros(size(I0, 1), 1);
oisCntR = 0; oisSumR = 0; oisCntP = 0; oisSumP = 0;

for i = 1:n
    id = ids(i).name(1:end-4);
    cntR_m = []; sumR_m = []; cntP_m = []; sumP_m = []; F_m = [];
    for a = 1:M
        ev_file = fullfile(data_dir, alpha_names{a}, 'nms-eval', [id '_ev1.txt']);
        assert(exist(ev_file, 'file') == 2, 'Missing %s', ev_file);
        I = dlmread(ev_file);
        cntR_m(:, a) = I(:, 2); sumR_m(:, a) = I(:, 3);
        cntP_m(:, a) = I(:, 4); sumP_m(:, a) = I(:, 5);
        [R, P, F] = local_computeRPF(I(:, 2), I(:, 3), I(:, 4), I(:, 5));
        F_m(:, a) = F;
    end
    T = I(:, 1);  % 阈值列(各粒度相同)

    % 逐阈值选 F 最高的粒度
    [imgF, sel] = max(F_m, [], 2);
    nT = numel(T);
    idx = sub2ind([nT, M], (1:nT)', sel);
    cntR_all = cntR_all + cntR_m(idx); sumR_all = sumR_all + sumR_m(idx);
    cntP_all = cntP_all + cntP_m(idx); sumP_all = sumP_all + sumP_m(idx);

    % OIS:本图在(最优阈值,该阈值对应粒度)处的 cnt/sum
    [~, k] = max(imgF);
    oisCntR = oisCntR + cntR_m(idx(k)); oisSumR = oisSumR + sumR_m(idx(k));
    oisCntP = oisCntP + cntP_m(idx(k)); oisSumP = oisSumP + sumP_m(idx(k));
end

% ODS:总曲线(逐阈值,各图用各自最优粒度)
[R_all, P_all, F_all] = local_computeRPF(cntR_all, sumR_all, cntP_all, sumP_all);
[odsR, odsP, odsF, odsT] = local_findBestRPF(T, R_all, P_all);
% OIS:总计数
[oisR, oisP, oisF] = local_computeRPF(oisCntR, oisSumR, oisCntP, oisSumP);
% AP:工具箱约定(edgesEvalDir.m 102-107 行),算在 best-matching 总曲线上
[~, k] = unique(R_all); k = k(end:-1:1); R2 = R_all(k); P2 = P_all(k); AP = 0;
if numel(R2) > 1
    apInterp = interp1(R2, P2, 0:.01:1);
    AP = sum(apInterp(~isnan(apInterp))) / 100;
end

% ================= Summary =================
fprintf('\n===== Single granularity (each level on its own) =====\n');
for a = 1:M
    fprintf('  alpha=%-4s  ODS = %.4f  OIS = %.4f  AP = %.4f\n', ...
        alpha_names{a}, per_ods(a), per_ois(a), per_AP(a));
end
fprintf('\n===== MuGE best-matching (%d granularities, per image per threshold selecting the best) =====\n', M);
fprintf('ODS = %.4f  (best thr = %.3f)\n', odsF, odsT);
fprintf('OIS = %.4f\n', oisF);
fprintf('AP  = %.4f  (toolbox convention, on the best-matching total curve)\n', AP);
fprintf('=================================================\n');
disp('DONE');
fprintf('Best single granularity ODS: alpha=%s (%.4f)\n', ...
    alpha_names{find(per_ods == max(per_ods), 1)}, max(per_ods));
fprintf('Best single granularity OIS: alpha=%s (%.4f)\n', ...
    alpha_names{find(per_ois == max(per_ois), 1)}, max(per_ois));

% ---------- local functions(参数逐字抄自 edgesEvalDir.m) ----------
function [R, P, F] = local_computeRPF(cntR, sumR, cntP, sumP)
R = cntR ./ max(eps, sumR); P = cntP ./ max(eps, sumP);
F = 2 * P .* R ./ max(eps, P + R);
end

function [bstR, bstP, bstF, bstT] = local_findBestRPF(T, R, P)
if numel(T) == 1
    bstT = T; bstR = R; bstP = P;
    bstF = 2 * P .* R ./ max(eps, P + R); return;
end
A = linspace(0, 1, 100); B = 1 - A; bstF = -1;
for j = 2:numel(T)
    Rj = R(j) .* A + R(j-1) .* B; Pj = P(j) .* A + P(j-1) .* B; Tj = T(j) .* A + T(j-1) .* B;
    Fj = 2 .* Pj .* Rj ./ max(eps, Pj + Rj); [f, k] = max(Fj);
    if f > bstF, bstT = Tj(k); bstR = Rj(k); bstP = Pj(k); bstF = f; end
end
end
