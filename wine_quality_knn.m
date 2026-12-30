% WINE_QUALITY_KNN  k-nearest-neighbour prediction of red wine quality,
% written from scratch (no toolbox).
%
% The number of neighbours is chosen with 10-fold cross-validation on the
% training set. The prediction is the mean quality of the k nearest
% training samples, rounded to the nearest quality level.

clc; clear; close all;
rng(0);

%% Data
raw = readmatrix(fullfile('data', 'winequality-red.csv'), ...
    'Delimiter', ';', 'NumHeaderLines', 1);
X = raw(:, 1:11);
y = raw(:, 12);

%% 70:30 split and z-score (statistics from the training set only)
N = size(X, 1);
idx = randperm(N);
nTrain = round(0.7*N);
tr = idx(1:nTrain);
te = idx(nTrain+1:end);

mu_x = mean(X(tr, :)); sd_x = std(X(tr, :));
Xz = (X - mu_x)./sd_x;
Xtr = Xz(tr, :); ytr = y(tr);
Xte = Xz(te, :); yte = y(te);

%% Cross-validation over k
Kmax = 50;
nFold = 10;
fold = mod(0:nTrain-1, nFold) + 1;
rmse = zeros(nFold, Kmax);

for f = 1:nFold
    val = (fold == f);
    D = pairwise_distance(Xtr(val, :), Xtr(~val, :));
    [~, order] = sort(D, 2);
    yfit = ytr(~val);
    neighbours = yfit(order(:, 1:Kmax));          % quality of the Kmax nearest
    running = cumsum(neighbours, 2)./(1:Kmax);    % mean of the first k, for every k
    rmse(f, :) = sqrt(mean((running - ytr(val)).^2, 1));
end
cvRmse = mean(rmse, 1);
[~, kBest] = min(cvRmse);

%% Test with the selected k
D = pairwise_distance(Xte, Xtr);
[~, order] = sort(D, 2);
pred = mean(ytr(order(:, 1:kBest)), 2);
predRounded = round(pred);

levels = min(y):max(y);
confusion = zeros(numel(levels));
for i = 1:numel(yte)
    r = yte(i) - levels(1) + 1;
    c = predRounded(i) - levels(1) + 1;
    confusion(r, c) = confusion(r, c) + 1;
end

fprintf('Selected k               : %d\n', kBest);
fprintf('Cross-validation RMSE    : %.3f\n', cvRmse(kBest));
fprintf('Test RMSE                : %.3f\n', sqrt(mean((pred - yte).^2)));
fprintf('Test accuracy (rounded)  : %.1f %%\n', mean(predRounded == yte)*100);
fprintf('Overestimated            : %.1f %%\n', mean(predRounded > yte)*100);
fprintf('Underestimated           : %.1f %%\n', mean(predRounded < yte)*100);
disp('Confusion matrix (rows: true quality, columns: predicted quality)');
disp(array2table(confusion, 'RowNames', compose('q%d', levels), ...
    'VariableNames', compose('q%d', levels)));

figure;
plot(1:Kmax, cvRmse, 'LineWidth', 1.5); hold on;
plot(kBest, cvRmse(kBest), 'o', 'MarkerSize', 8, 'LineWidth', 1.5); hold off;
xlabel('Number of neighbours k'); ylabel('Cross-validation RMSE'); grid on;
title('kNN: choosing k');
if ~exist('results', 'dir'), mkdir('results'); end
exportgraphics(gcf, fullfile('results', 'knn_cv_rmse.png'), 'Resolution', 150);

function D = pairwise_distance(A, B)
% Euclidean distance between every row of A and every row of B.
    D = sqrt(max(sum(A.^2, 2) + sum(B.^2, 2)' - 2*(A*B'), 0));
end
