clc;clear all;close all

%Intitial values and data
rng('default');
theta = load("ThetaClean.mat");
thetadot = load("ThetaDotClean.mat");
time = load("timeClean.mat");
mse = 0;
mse2 = 0;
mse3 = 0;

theta = theta.thetaMatrix;
thetadot = thetadot.omegaMatrix;
time = time.tMatrix;

% Finding Thetadot2
thetadot2 = diff(thetadot) ./ diff(time);

%converting matrix size to 1000x10
theta = theta(1:1000, :);
thetadot = thetadot(1:1000, :);
time = time(1:1000, :);

%% plotting
% displacement
legend1 = {'Trajectory 1', 'Trajectory 2', 'Trajectory 3', 'Trajectory 4', ...
    'Trajectory 5', 'Trajectory 6', 'Trajectory 7', 'Trajectory 8', ...
    'Trajectory 9', 'Trajectory 10'};
figure(1)
for i=1:10
    plot(time(:, i), theta(:, i), '.')
    hold on
end

xlabel('Time')
ylabel('$\theta$', 'Interpreter', 'latex', 'FontSize', 14);
title('Clean Angular Data Displacement')
legend(legend1, 'Location', 'eastoutside')

%velocity
figure(2)
for i=1:10
    plot(time(:, i), thetadot(:, i), '.')
    hold on
end

xlabel('Time')
ylabel('$\dot{\theta}$', 'Interpreter', 'latex', 'FontSize', 14);
title('Clean Angular Data Velocity')
legend(legend1, 'Location', 'eastoutside')

%acceleration
figure(3)
for i=1:10
    plot(time(:, i), thetadot2(:, i), '.')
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

%plotting
x_labels = {'$\theta$', '$\theta^2$', '$\dot{\theta}$', '$\dot{\theta}^2$', ...
            '$\theta\dot{\theta}$', '$\sin(\theta)$', '$\cos(\theta)$', ...
            '$\sin^2(\theta)$', '$\cos^2(\theta)$', '$\sin(\dot{\theta})$', ...
            '$\cos(\dot{\theta})$', '$\sin^2(\dot{\theta})$', '$\cos^2(\dot{\theta})$'};

for i = 1:13
    if i < 10
        figure(4)
        subplot(3, 3, i)
        plot(L(:, i), thetadot2(:), '.', "LineWidth", 1)
        ylabel('$\ddot{\theta}$', 'Interpreter', 'latex')
        xlabel(x_labels{i}, 'Interpreter', 'latex')
    else
        figure(5)
        subplot(2, 2, i-9)
        plot(L(:, i), thetadot2(:), '.', "LineWidth", 1)
        ylabel('$\ddot{\theta}$', 'Interpreter', 'latex')
        xlabel(x_labels{i}, 'Interpreter', 'latex')
    end
end

figure(4)
sgtitle('Visualization of Functions of the Clean Data')
figure(5)
sgtitle('Visualization of Functions of the Clean Data Continued')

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

[w, Ytrain_pred, Ytest_pred] = least_squares_regression(Ltrain_norm, Ytrain, Ltest_norm);

%Weight bar chart
figure(6)
bar(abs(w))

title('Least squares Regression Clean Results', 'FontSize', 14)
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
[w2, Ytrain_pred2, Ytest_pred2] = ridge_regression(Ltrain_norm, Ytrain, Ltest_norm, lambda);

%Weight bar chart
figure(7)
bar(abs(w2))

title('Ridge Regression Clean Results', 'FontSize', 14)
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
[w3, Ytrain_pred3, Ytest_pred3] = lasso_regression(Ltrain_norm, Ytrain, Ltest_norm, lambda);

%Weight bar chart
figure(8)
bar(abs(w3))

title('Lasso Regression Clean Results', 'FontSize', 14)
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