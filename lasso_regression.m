function [w, Ytrain_pred, Ytest_pred] = lasso_regression(Ltrain_norm, Ytrain, Ltest_norm, lambda)
f = @(w) sum((Ytrain - Ltrain_norm*w).^2) + lambda * sum(abs(w));

options = optimset('MaxFunEvals', 10000, 'MaxIter', 10000, 'Display', 'off');

[w_initial] = least_squares_regression(Ltrain_norm, Ytrain, Ltest_norm);

w = fminsearch(f, w_initial, options);
Ytrain_pred = Ltrain_norm * w;
Ytest_pred  = Ltest_norm * w;
end