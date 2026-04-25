clc;clear all; close all

%Intitial values and data
rng('default');
theta = load("ThetaClean.mat");
thetadot = load("ThetaDotClean.mat");
time = load("timeClean.mat");
mse = 0;
lambda = logspace(-3,1,100);
k = 10;
msenet = zeros(length(lambda), 1);
msefold = zeros(k, 1);

theta = theta.thetaMatrix;
thetadot = thetadot.omegaMatrix;
time = time.tMatrix;

% Finding Thetadot2
thetadot2 = diff(thetadot) ./ diff(time);

%converting matrix size to 1000x10
theta = theta(1:1000, :);
thetadot = thetadot(1:1000, :);
time = time(1:1000, :);

%% Library Matrix
theta = theta(:);
thetadot = thetadot(:);
thetadot2 = thetadot2(:);
time = time(:);

L = [theta, theta.^2, thetadot, thetadot.^2, theta.*thetadot, sin(theta), cos(theta), sin(theta).^2, cos(theta).^2, sin(thetadot), cos(thetadot), sin(thetadot).^2, cos(thetadot).^2];

%% normalizing and partitioning data
%partitioning data
N = size(L, 1);
c = cvpartition(N, "HoldOut", 0.2); %holdout means no folds i.e. 1 random set for training and testing
trainIdx = training(c);
testIdx = test(c);

%distributing data to train and test matrixes
Ltrain = L(trainIdx, :);
Ltest = L(testIdx, :);
Ytrain = thetadot2(trainIdx, :);
Ytest = thetadot2(testIdx, :);

%normalizing data
[Ltrain_norm, mu, sigma] = normalize(Ltrain);
Ltest_norm = normalize(Ltest, 'center', mu, 'scale', sigma);

Nf = size(Ltrain_norm, 1);
cf = cvpartition(Nf, 'KFold', k);

for l = 1:length(lambda)
    for i = 1:k
        mse2 = 0;
        trainIdxf = training(cf, i);
        testIdxf = test(cf, i);
        
        %distributing data to train and test matrixes
        Ltrainf = Ltrain_norm(trainIdxf, :);
        Ltestf = Ltrain_norm(testIdxf, :);
        Ytrainf = Ytrain(trainIdxf, :);
        Ytestf = Ytrain(testIdxf, :);

        [~, ~, Ytestf_pred] = lasso_regression(Ltrainf, Ytrainf, Ltestf, lambda(l));

        for j = 1:length(Ytestf_pred)
            mse2 = mse2 + (1 / length(Ytestf_pred)) * (Ytestf(j) - Ytestf_pred(j))^2;
        end

        msefold(i) = mse2;
    end
    msenet(l) = mean(msefold);

end

[msemin, min_idx] = min(msenet);
lambdamin = lambda(min_idx);
fprintf('The lambda that leads to a minimum MSE is: \n %f \n with a MSE of \n %f', lambdamin, msemin)

figure(1)
semilogx(lambda, msenet, 'o', 'LineWidth', 1.5, 'MarkerFaceColor', 'b')
grid on
xlabel('$\lambda$', 'Interpreter', 'latex', 'FontSize', 14)
ylabel("Average MSE for 10-Fold Regression")
title("Average MSE vs. Lambda for 10-fold Lasso Regression")
ylim([min(msenet),max(msenet)])