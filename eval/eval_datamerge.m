% Metric computation for demo_datamerge.py output: NMS + edgesEvalDir on the
% predict-view/mat directory (121 mats, key=result, GT-sized, names = lst stems)
% against E:/datamerge/gt_mat_test -> ODS / OIS / AP printed once.
%
% Pair with:
%   python demo_datamerge.py                    (writes output/sauge/datamerge/predict-view)
%   run this file in MATLAB                     (R2025b local)
% For the whole epoch curve instead (server logs copied back), use
% eval_datamerge_epochs.m.

% ---- edit these two lines ----
mat_dir = 'E:/SAUGE-yuan/output/sauge_yuan/datamerge/predict-view/mat';
gtDir   = 'E:/datamerge/gt_mat_test';
% --------------------------------

addpath(genpath('./edges'));
addpath(genpath('./toolbox.badacost.public'));

nms_dir = fullfile(fileparts(mat_dir), 'nms');
if ~exist(nms_dir, 'dir'), mkdir(nms_dir); end
files = dir(fullfile(mat_dir, '*.mat'));
assert(~isempty(files), 'no .mat under %s -- run demo_datamerge.py first', mat_dir);

% ---- NMS (same params as eval_mc_epochs.m / eval_mc_fold1.m) ----
if numel(dir(fullfile(nms_dir, '*.png'))) ~= numel(files)
    fprintf('NMS on %d files\n', numel(files));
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
    fprintf('NMS cache hit (%d pngs)\n', numel(dir(fullfile(nms_dir, '*.png'))));
end

% ---- evaluate ----
[odsF, ~, ~, ~, oisF, ~, ~, AP] = edgesEvalDir( ...
    'resDir', nms_dir, 'gtDir', gtDir, 'thin', 1, ...
    'pDistr', {{'type', 'parfor'}}, 'maxDist', 0.0075);

fprintf('\n===== datamerge test (121 imgs, fused output, full image) =====\n');
fprintf('ODS = %.4f  OIS = %.4f  AP = %.4f\n', odsF, oisF, AP);
fprintf('===============================================================\n');
