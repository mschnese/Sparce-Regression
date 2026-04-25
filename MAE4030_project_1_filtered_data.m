clc;clear all;close all
rng('default');

%Intitial values and data
rng('default');
theta = load("ThetaNoisy.mat");
thetadot = load("ThetaDotNoisy.mat");
time = load("timeNoisy.mat");
theta_2 = load("ThetaClean.mat");
thetadot_2 = load("ThetaDotClean.mat");
time_2 = load("timeClean.mat");
mse = 0;
mse2 = 0;
mse3 = 0;

theta = theta.thetaMatrix;
thetadot = thetadot.omegaMatrix;
time = time.tMatrix;

%% Filtering
n = size(theta, 1);
fhat = fft(theta);
PSD = fhat .* conj(fhat) / n;
indices = PSD < 5; 
fhat(indices) = 0;
theta = real(ifft(fhat));

fhat_dot = fft(thetadot);
PSD_dot = fhat_dot .* conj(fhat_dot) / n;
indices_dot = PSD_dot < 5;
fhat_dot(indices_dot) = 0;
thetadot = real(ifft(fhat_dot));

% Finding Thetadot2
thetadot2 = diff(thetadot) ./ diff(time);

%converting matrix size to 1000x10
theta = theta(1:1000, :);
thetadot = thetadot(1:1000, :);
time = time(1:1000, :);

theta_2 = theta_2.thetaMatrix;
thetadot_2 = thetadot_2.omegaMatrix;
time_2 = time_2.tMatrix;

% Finding Thetadot2
thetadot2_2 = diff(thetadot_2) ./ diff(time_2);

%converting matrix size to 1000x10
theta_2 = theta_2(1:1000, :);
thetadot_2 = thetadot_2(1:1000, :);
time_2 = time_2(1:1000, :);

%% plotting
% displacement
legend1 = {'Trajectory 1', 'Trajectory 2', 'Trajectory 3', 'Trajectory 4', ...
    'Trajectory 5', 'Trajectory 6', 'Trajectory 7', 'Trajectory 8', ...
    'Trajectory 9', 'Trajectory 10'};
figure(1)
subplot(2, 1, 1)
for i=1:10
    plot(time(:, i), theta(:, i), '.')
    hold on
end
title('Filtered Angular Data Displacement')
legend(legend1, 'Location', 'eastoutside')

subplot(2, 1, 2)
for i=1:10
    plot(time_2(:, i), theta_2(:, i), '.')
    hold on
end

xlabel('Time')
ylabel('$\theta$', 'Interpreter', 'latex', 'FontSize', 14);
title('Clean Angular Data Displacement')
legend(legend1, 'Location', 'eastoutside')

%velocity
figure(2)
subplot(2, 1, 1)
for i=1:10
    plot(time(:, i), thetadot(:, i), '.')
    hold on
end
title('Filtered Angular Data Velocity')
legend(legend1, 'Location', 'eastoutside')

subplot(2, 1, 2)
for i=1:10
    plot(time_2(:, i), thetadot_2(:, i), '.')
    hold on
end

xlabel('Time')
ylabel('$\dot{\theta}$', 'Interpreter', 'latex', 'FontSize', 14);
title('Clean Angular Data Velocity')
legend(legend1, 'Location', 'eastoutside')

%acceleration
figure(3)
subplot(2, 1, 1)
for i=1:10
    plot(time(:, i), thetadot2(:, i), '.')
    hold on
end
title('Filtered Angular Data Acceleration')
legend(legend1, 'Location', 'eastoutside')

subplot(2, 1, 2)
for i=1:10
    plot(time_2(:, i), thetadot2_2(:, i), '.')
    hold on
end

xlabel('Time')
ylabel('$\ddot{\theta}$', 'Interpreter', 'latex', 'FontSize', 14);
title('Clean Angular Data Acceleration')
legend(legend1, 'Location', 'eastoutside')

%% Library Matrix
theta = theta(:);
thetadot = thetadot(:);
thetadot2 = thetadot2(:);
time = time(:);

L = [theta, theta.^2, thetadot, thetadot.^2, theta.*thetadot, sin(theta), cos(theta), sin(theta).^2, cos(theta).^2, sin(thetadot), cos(thetadot), sin(thetadot).^2, cos(thetadot).^2];

x_labels = {'$\theta$', '$\theta^2$', '$\dot{\theta}$', '$\dot{\theta}^2$', ...
            '$\theta\dot{\theta}$', '$\sin(\theta)$', '$\cos(\theta)$', ...
            '$\sin^2(\theta)$', '$\cos^2(\theta)$', '$\sin(\dot{\theta})$', ...
            '$\cos(\dot{\theta})$', '$\sin^2(\dot{\theta})$', '$\cos^2(\dot{\theta})$'};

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

mdl = fitlm(Ltrain_norm, Ytrain, 'Intercept', false);
w = mdl.Coefficients.Estimate;

Ytrain_pred = Ltrain_norm * w;
Ytest_pred  = Ltest_norm * w;

%Weight bar chart
figure(4)
bar(abs(w))

title('Least squares Regression Filtered Results', 'FontSize', 14)
ylabel('Coefficient Magnitude')
xticks(1:13)
xticklabels(x_labels)
xtickangle(25)
set(gca, 'TickLabelInterpreter', 'latex')

for i = 1:length(Ytest_pred)
    mse = mse + (1 / length(Ytest_pred)) * (Ytest(i) - Ytest_pred(i))^2;
end


%% Ridge Regression
lambda = 0.1;

w2 = ridge(Ytrain, Ltrain_norm, lambda, 0);
intercept_ridge = w2(1);
w2 = w2(2:end);

Ytrain_pred2 = Ltrain_norm * w2 + intercept_ridge;
Ytest_pred2  = Ltest_norm * w2 + intercept_ridge;

%Weight bar chart
figure(5)
bar(abs(w2))

title('Ridge Regression Filtered Results', 'FontSize', 14)
ylabel('Coefficient Magnitude')
xticks(1:13)
xticklabels(x_labels)
xtickangle(25)
set(gca, 'TickLabelInterpreter', 'latex')

for i = 1:length(Ytest_pred2)
    mse2 = mse2 + (1 / length(Ytest_pred2)) * (Ytest(i) - Ytest_pred2(i))^2;
end

%% Lasso Regression
lambda = 0.1;

[w3, fitInfo] = lasso(Ltrain_norm, Ytrain, 'Lambda', lambda, 'Standardize', false, 'Intercept', false);

Ytrain_pred3 = Ltrain_norm * w3;
Ytest_pred3  = Ltest_norm * w3;

%Weight bar chart
figure(6)
bar(abs(w3))

title('Lasso Regression Filtered Results', 'FontSize', 14)
ylabel('Coefficient Magnitude')
xticks(1:13)
xticklabels(x_labels)
xtickangle(25)
set(gca, 'TickLabelInterpreter', 'latex')

for i = 1:length(Ytest_pred3)
    mse3 = mse3 + (1 / length(Ytest_pred3)) * (Ytest(i) - Ytest_pred3(i))^2;
end

%% Finding Real Coefficients
w_ls_unnormalized = w ./ sigma';
fprintf('True Coefficient for theta_dot (Damping) for Least-Squares: \n %f\n', w_ls_unnormalized(3))
fprintf('True Coefficient for sin(theta) (Gravity): \n %f\n\n', w_ls_unnormalized(6))

w_ridge_unnormalized = w2 ./ sigma';
fprintf('True Coefficient for theta_dot (Damping) for Ridge: \n %f\n', w_ridge_unnormalized(3))
fprintf('True Coefficient for sin(theta) (Gravity): \n %f\n\n', w_ridge_unnormalized(6))

w_lasso_unnormalized = w3 ./ sigma';
fprintf('True Coefficient for theta_dot (Damping) for Lasso: \n %f\n', w_lasso_unnormalized(3))
fprintf('True Coefficient for sin(theta) (Gravity): \n %f\n\n', w_lasso_unnormalized(6))