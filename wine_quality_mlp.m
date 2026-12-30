% WINE_QUALITY_MLP  Multilayer perceptron trained with backpropagation,
% written from scratch (no toolbox), to classify white wine quality.
%
% Steps: one-hot targets, scaling to [-5, 5], z-score, 70:30 split,
% Nguyen-Widrow weight initialisation, online backpropagation with
% momentum, evaluation on the held-out set.

clc; clear; close all;
rng(0);

%% Data
raw = readmatrix(fullfile('data', 'winequality-white.csv'), ...
    'Delimiter', ';', 'NumHeaderLines', 1);
X = raw(:, 1:11);                 % 11 physicochemical features
q = raw(:, 12);                   % quality score
classes = unique(q)';             % quality levels present in the data
T = double(q == classes);         % one-hot targets, one column per level

%% 70:30 split
N = size(X, 1);
idx = randperm(N);
nTrain = round(0.7*N);
tr = idx(1:nTrain);
te = idx(nTrain+1:end);

%% Scaling to [-5, 5], then z-score (statistics from the training set only)
lo = -5; hi = 5;
xmin = min(X(tr, :)); xmax = max(X(tr, :));
Xs = lo + (X - xmin).*(hi - lo)./(xmax - xmin);
mu_x = mean(Xs(tr, :)); sd_x = std(Xs(tr, :));
Xz = (Xs - mu_x)./sd_x;

Xtr = Xz(tr, :); Ttr = T(tr, :);
Xte = Xz(te, :); Tte = T(te, :);

%% Network: n inputs, p hidden neurons, m outputs
n = size(Xtr, 2);
p = 11;
m = size(Ttr, 2);

V  = -0.5 + rand(n, p);           % input to hidden weights
W  = -0.5 + rand(p, m);           % hidden to output weights
w0 = -0.5 + rand(1, m);           % output biases

% Nguyen-Widrow initialisation of the hidden layer
beta = 0.7*p^(1/n);
V  = beta*V./sqrt(sum(V.^2, 1));
v0 = -beta + 2*beta*rand(1, p);   % hidden biases

%% Training
alpha    = 0.3;                   % learning rate
momentum = 0.6;
maxEpoch = 1000;
targetErr = 0.01;

sigmoid = @(a) 1./(1 + exp(-a));

dV = zeros(n, p); dv0 = zeros(1, p);
dW = zeros(p, m); dw0 = zeros(1, m);
errEpoch = zeros(1, maxEpoch);

for ep = 1:maxEpoch
    sse = 0;
    for s = randperm(nTrain)
        x = Xtr(s, :);
        t = Ttr(s, :);

        % forward pass
        z = sigmoid(x*V + v0);
        y = sigmoid(z*W + w0);

        % backward pass
        e  = y - t;
        dk = e.*y.*(1 - y);
        dj = (dk*W').*z.*(1 - z);

        % weight updates with momentum
        dW  = alpha*(z'*dk) + momentum*dW;
        dw0 = alpha*dk      + momentum*dw0;
        dV  = alpha*(x'*dj) + momentum*dV;
        dv0 = alpha*dj      + momentum*dv0;

        W = W - dW;  w0 = w0 - dw0;
        V = V - dV;  v0 = v0 - dv0;

        sse = sse + 0.5*sum(e.^2);
    end
    errEpoch(ep) = sse/nTrain;
    if errEpoch(ep) < targetErr
        break;
    end
end
errEpoch = errEpoch(1:ep);

%% Evaluation
Ytr = sigmoid(sigmoid(Xtr*V + v0)*W + w0);
Yte = sigmoid(sigmoid(Xte*V + v0)*W + w0);

[~, predTr] = max(Ytr, [], 2);  [~, trueTr] = max(Ttr, [], 2);
[~, predTe] = max(Yte, [], 2);  [~, trueTe] = max(Tte, [], 2);

accTr = mean(predTr == trueTr)*100;
accTe = mean(predTe == trueTe)*100;
within1 = mean(abs(classes(predTe) - classes(trueTe)) <= 1)*100;
majority = max(mean(Ttr))*100;

confusion = zeros(m);
for i = 1:numel(trueTe)
    confusion(trueTe(i), predTe(i)) = confusion(trueTe(i), predTe(i)) + 1;
end

fprintf('Epochs run             : %d\n', ep);
fprintf('Final training error   : %.4f\n', errEpoch(end));
fprintf('Training accuracy      : %.1f %%\n', accTr);
fprintf('Test accuracy          : %.1f %%\n', accTe);
fprintf('Test within one level  : %.1f %%\n', within1);
fprintf('Majority class baseline: %.1f %%\n', majority);
disp('Confusion matrix (rows: true quality, columns: predicted quality)');
disp(array2table(confusion, 'RowNames', compose('q%d', classes), ...
    'VariableNames', compose('q%d', classes)));

figure;
plot(errEpoch, 'LineWidth', 1.5);
xlabel('Epoch'); ylabel('Error per sample (half sum of squared errors)'); grid on;
title('MLP training error');
if ~exist('results', 'dir'), mkdir('results'); end
exportgraphics(gcf, fullfile('results', 'mlp_training_error.png'), 'Resolution', 150);
