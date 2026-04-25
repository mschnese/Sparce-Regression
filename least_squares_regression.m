function [w, Ytrain_pred, Ytest_pred] = least_squares_regression(Ltrain_norm, Ytrain, Ltest_norm)
w = inv(transpose(Ltrain_norm) * Ltrain_norm) * transpose(Ltrain_norm) * Ytrain;

Ytrain_pred = Ltrain_norm * w;
Ytest_pred  = Ltest_norm * w;

end