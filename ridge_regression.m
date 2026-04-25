function [w, Ytrain_pred, Ytest_pred] = ridge_regression(Ltrain_norm, Ytrain, Ltest_norm, lambda)
[~, num_cols] = size(Ltrain_norm);

w = inv(transpose(Ltrain_norm) * Ltrain_norm + lambda * eye(num_cols)) * transpose(Ltrain_norm) * Ytrain;

Ytrain_pred = Ltrain_norm * w;
Ytest_pred  = Ltest_norm * w;
end