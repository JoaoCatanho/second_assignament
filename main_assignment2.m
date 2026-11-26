% In main_assignment2.m:
clear; clc; close all;
L = ann_lib();


C = L.load_concrete(fullfile('Datasets', 'Concrete_Data.csv'));
fprintf('\n=== CONCRETE: %d observacoes, %d entradas ===\n', size(C.X,1), size(C.X,2));
L.describe([C.X C.y], [C.names {C.target}], [C.units {C.target_unit}]);

M = L.load_melbourne(fullfile('Datasets', 'daily-minimum-temperatures-in-me.csv'));
fprintf('\n=== MELBOURNE ===\n');
L.describe(M.y, {M.target}, {M.target_unit});
M.info = L.check_series(M.dates, M.y);


% ---- fase 2 ------ %
f = L.plot_histograms([C.X C.y], [C.names {C.target}], [C.units {C.target_unit}]);
L.save_plot(f, 'concrete_hist');
close(f);

[R, f] = L.plot_correlation_matrix([C.X C.y], [C.names {C.target}]);
L.save_plot(f, 'concrete_corr');
close(f);
fprintf('\n=== CONCRETE: correlacao de cada entrada com a resistencia ===\n');
[~, ord] = sort(abs(R(1:end-1, end)), 'descend');
for j = ord'
  fprintf('  %-18s r = %+.3f\n', C.names{j}, R(j, end));
end

% Scatter de cada entrada contra a resistencia
f = L.plot_scatter_vs_y(C.X, C.y, C.names, 'Strength (MPa)');
L.save_plot(f, 'concrete_scatter');
close(f);

% --- Melbourne: autocorrelacao testes, depois é retirar
r = L.autocorrelation(M.y, 730);
fprintf('\n=== MELBOURNE: ACF ===\n');
fprintf('r(0)=%.3f  r(1)=%.3f  r(2)=%.3f  r(3)=%.3f  r(7)=%.3f\n', r(1), r(2), r(3), r(4), r(8));
fprintf('r(182)=%.3f (meio ano)  r(365)=%.3f (um ano)\n', r(183), r(366));

% --- Melbourne
E = L.plot_melbourne_eda(M.dates, M.y, 730);
fprintf('\n=== MELBOURNE: EDA ===\n');
fprintf('Mes mais quente: %.1f C | mes mais frio: %.1f C\n', max(E.month_mean), min(E.month_mean));
fprintf('ACF: r(1)=%.3f r(2)=%.3f r(3)=%.3f r(182)=%.3f r(365)=%.3f\n', E.acf(2), E.acf(3), E.acf(4), E.acf(183), E.acf(366));
fprintf('Variacoes bruscas (> 4 desvios = %.1f C): %d\n', 4*E.diff_std, numel(E.jumps));

[Xc, Cnames, Cunits] = L.concrete_features(C.X, C.names, C.units);
fprintf('\n=== CONCRETE: %d x %d (8 originais + logAge + W/C) ===\n', size(Xc, 1), size(Xc, 2));
r = corrcoef([Xc C.y]);
fprintf('r(Age, y) = %.3f | r(logAge, y) = %.3f | r(W/C, y) = %.3f\n', r(8, end), r(9, end), r(10, end));
disp(Xc(1:3, 8:10))

% ---Melbourne: preencher os 2 dias em falta
[Md, My, filled] = L.fill_gaps(M.dates, M.y);
fprintf('\n=== MELBOURNE ===\n');
fprintf('Dias antes: %d | depois: %d | preenchidos: %d\n', numel(M.y), numel(My), sum(filled));
for k = find(filled)'
  fprintf('  %s -> %.2f C  (vizinhos: %.1f e %.1f)\n', datestr(Md(k), 'yyyy-mm-dd'), My(k), My(k-1), My(k+1));
end

% PACF (justificacao da janela p)
pc = L.pacf(My, 15);
fprintf('PACF k=1..15: %s\n', sprintf('%.2f ', pc));
fprintf('Limite 95%%: +-%.3f\n', 1.96 / sqrt(numel(My)));

% ---Melbourne: tabela de entradas (janela p = 7, por agora fixo)
[Xm, tm, im] = L.make_lags(My, Md, 7);
fprintf('Tabela Melbourne: %d x %d | alvos: %d\n', size(Xm, 1), size(Xm, 2), numel(tm));
fprintf('Linha 1: %s| alvo %.1f\n', sprintf('%.2f ', Xm(1, :)), tm(1));
fprintf('Hoje = %s  ->  alvo = %s\n', datestr(Md(im(1)), 'yyyy-mm-dd'), datestr(Md(im(1) + 1), 'yyyy-mm-dd'));

%--- Melbourne: particao cronologica 70/15/15
F_TR = 0.70; F_VA = 0.15;
[itr_m, iva_m, ite_m] = L.split_chrono(numel(tm), F_TR, F_VA);
dt = Md(im + 1);   % data do ALVO de cada linha
fprintf('Treino: %d (%s a %s)\n', numel(itr_m), datestr(dt(itr_m(1)), 'yyyy-mm-dd'), datestr(dt(itr_m(end)), 'yyyy-mm-dd'));
fprintf('Valid.: %d (%s a %s)\n', numel(iva_m), datestr(dt(iva_m(1)), 'yyyy-mm-dd'), datestr(dt(iva_m(end)), 'yyyy-mm-dd'));
fprintf('Teste : %d (%s a %s)\n', numel(ite_m), datestr(dt(ite_m(1)), 'yyyy-mm-dd'), datestr(dt(ite_m(end)), 'yyyy-mm-dd'));

% --- Escolha da janela p (AR linear + sin/cos, erro na VALIDACAO)
F_TR = 0.70; F_VA = 0.15;
[P, tab] = L.choose_window(My, Md, [1 2 3 5 7 10 14 21 30], F_TR, F_VA);
fprintf('Escolha da janela (RMSE de validacao):\n');
fprintf('  p = %2d  ->  %.4f C\n', tab');
fprintf('Janela escolhida: p = %d\n', P);

[Xm, tm, im] = L.make_lags(My, Md, P);   % <- antes estava 7

% --- Concrete: particao aleatoria 70/15/15 (semente 42)
SEED = 42;
[itr_c, iva_c, ite_c] = L.split_random(size(Xc, 1), F_TR, F_VA, SEED);
fprintf('\n=== CONCRETE: PARTICAO ===\n');
fprintf('Treino %d | Valid. %d | Teste %d\n', numel(itr_c), numel(iva_c), numel(ite_c));
fprintf('Primeiros indices de teste: %s\n', sprintf('%d ', ite_c(1:5)));
fprintf('Media de y: treino %.1f | valid. %.1f | teste %.1f MPa\n', mean(C.y(itr_c)), mean(C.y(iva_c)), mean(C.y(ite_c)));
fprintf('Sobreposicao treino/valid.: %d | total de linhas usadas: %d\n', numel(intersect(itr_c, iva_c)), numel(unique([itr_c; iva_c; ite_c])));

% --- Teste do scaler (Concrete)
S  = L.fit_scaler(Xc(itr_c, :));
fprintf('\n=== SCALER (Concrete) ===\n');
fprintf('Cement: media %.1f | desvio %.1f\n', S.mu(1), S.sigma(1));
Ztr = L.apply_scaler(Xc(itr_c, :), S);
Zte = L.apply_scaler(Xc(ite_c, :), S);
fprintf('Cement normalizado - treino: media %.3f desvio %.3f | teste: media %.3f desvio %.3f\n', mean(Ztr(:, 1)), std(Ztr(:, 1)), mean(Zte(:, 1)), std(Zte(:, 1)));
fprintf('Exemplo: Cement %.1f -> z = %.3f\n', Xc(itr_c(1), 1), Ztr(1, 1));
Xback = L.invert_scaler(Ztr, S);
fprintf('Erro maximo ao desfazer: %g\n', max(abs(Xback(:) - reshape(Xc(itr_c, :), [], 1))));

%% ===== PASSO 4: PACOTES D =====
% Nomes das colunas do Melbourne: T(t-6) ... T(t), sin_doy, cos_doy
Mnames = cell(1, P + 2);
for j = 1:P
  Mnames{j} = sprintf('T(t-%d)', P - j);
end
Mnames{P}     = 'T(t)';
Mnames{P + 1} = 'sin_doy';
Mnames{P + 2} = 'cos_doy';

Dc = L.build_D(Xc, C.y, itr_c, iva_c, ite_c, Cnames);
Dm = L.build_D(Xm, tm,  itr_m, iva_m, ite_m, Mnames);
Dm.dates_target = Md(im + 1);   % data de cada alvo (para graficos)
Dm.persist      = Xm(:, P);     % T(t) em C: modelo "amanha = hoje"

fprintf('\n=== PACOTES D ===\n');
fprintf('Concrete : Xtr %dx%d | Xva %dx%d | Xte %dx%d | d = %d\n', size(Dc.Xtr), size(Dc.Xva), size(Dc.Xte), Dc.d);
fprintf('Melbourne: Xtr %dx%d | Xva %dx%d | Xte %dx%d | d = %d\n', size(Dm.Xtr), size(Dm.Xva), size(Dm.Xte), Dm.d);
fprintf('Concrete  y: media %.2f MPa | desvio %.2f MPa\n', Dc.mu_y, Dc.sigma_y);
fprintf('Melbourne y: media %.2f C   | desvio %.2f C\n', Dm.mu_y, Dm.sigma_y);
fprintf('Nomes Melbourne: %s\n', strjoin(Dm.names, ', '));

e = Dm.persist(Dm.idx.te) - tm(Dm.idx.te);
fprintf('Persistencia (amanha = hoje), RMSE teste: %.3f C\n', sqrt(mean(e .^ 2)));

save('dados_preparados.mat', 'Dc', 'Dm', '-v7');
fprintf('Guardado: dados_preparados.mat\n');

%% ===== PASSO 5: REDE - TESTES =====
ARCHS      = 'ABC';                                   % as 3 arquiteturas
ARCH_NAMES = {'Referencia', 'Larga', 'Profunda'};
DATASETS      = {Dc, Dm};                             % os 2 pacotes de dados
DATASET_NAMES = {'Concrete', 'Melbourne'};

% --- Numero de parametros (confirmar com a formula do enunciado: 101, 1001, 1091)
fprintf('\n=== REDE: NUMERO DE PARAMETROS ===\n');
for a = 1:3
  fprintf('%s (%-10s): d=8 -> %4d | Concrete d=%d -> %4d | Melbourne d=%d -> %4d\n', ARCHS(a), ARCH_NAMES{a}, L.count_params(L.architecture_sizes(8, ARCHS(a))), Dc.d, L.count_params(L.architecture_sizes(Dc.d, ARCHS(a))), Dm.d, L.count_params(L.architecture_sizes(Dm.d, ARCHS(a))));
end

% --- Glorot: os pesos da 1.a camada tem de ficar dentro de +-sqrt(6/(n_in+n_out))
layer_sizes = L.architecture_sizes(Dc.d, 'A');
theta = L.init_params(layer_sizes, 1);
first_layer_weights = theta(1 : layer_sizes(2) * layer_sizes(1));
fprintf('Glorot camada 1 (A): limite teorico +-%.3f | min %.3f | max %.3f\n', sqrt(6 / (layer_sizes(1) + layer_sizes(2))), min(first_layer_weights), max(first_layer_weights));

% --- Verificacao do gradiente (bonus): backprop vs diferencas finitas
fprintf('\n=== VERIFICACAO DO GRADIENTE (50 amostras de treino) ===\n');
for k = 1:2
  D = DATASETS{k};
  for a = 1:3
    layer_sizes = L.architecture_sizes(D.d, ARCHS(a));
    theta = L.init_params(layer_sizes, 1);
    [max_rel_error, rel_norm_error] = L.gradient_check(theta, layer_sizes, D.Xtr(1:50, :), D.ytr(1:50));
    fprintf('%-9s %s: erro relativo max = %.2e | ||ga-gn||/||ga+gn|| = %.2e\n', DATASET_NAMES{k}, ARCHS(a), max_rel_error, rel_norm_error);
  end
end

% --- Treino de teste: os 3 algoritmos a partir dos mesmos pesos (Concrete, rede A)
fprintf('\n=== TREINO DE TESTE (Concrete, rede A, 200 epocas) ===\n');
layer_sizes = L.architecture_sizes(Dc.d, 'A');
theta0 = L.init_params(layer_sizes, 1);
opts = struct('epochs', 200, 'seed', SEED);   % so o que muda de treino para treino
opts.learning_rate = 0.01;
[theta_gd, hist_gd]     = L.train_minibatch_gd(theta0, layer_sizes, Dc.Xtr, Dc.ytr, Dc.Xva, Dc.yva, opts);
opts.learning_rate = 0.001;
[theta_adam, hist_adam] = L.train_adam(theta0, layer_sizes, Dc.Xtr, Dc.ytr, Dc.Xva, Dc.yva, opts);
[theta_bfgs, hist_bfgs] = L.train_bfgs(theta0, layer_sizes, Dc.Xtr, Dc.ytr, Dc.Xva, Dc.yva, opts);
THETAS     = {theta_gd, theta_adam, theta_bfgs};
HISTORIES  = {hist_gd, hist_adam, hist_bfgs};
ALGORITHMS = {'SGD', 'Adam', 'BFGS'};
for i = 1:3
  M = L.evaluate_model(THETAS{i}, layer_sizes, Dc, 'va');  % so validacao: o teste fica para o fim
  fprintf('%-4s: melhor val. %.4f (epoca %3d) | val. RMSE %.2f MPa  R2 %.3f | %.2f s\n', ALGORITHMS{i}, HISTORIES{i}.best_val_loss, HISTORIES{i}.best_epoch, M.RMSE, M.R2, HISTORIES{i}.elapsed_s);
end

% curvas de treino (continua) e validacao (tracejado) dos 3 algoritmos
f = figure('Position', [100 100 1000 450]);
colors = {'b', 'r', [0 0.6 0]};
for i = 1:3
  semilogy(1:opts.epochs, HISTORIES{i}.train_loss, '-',  'Color', colors{i}); hold on;
  semilogy(1:opts.epochs, HISTORIES{i}.val_loss,   '--', 'Color', colors{i});
end
legend('SGD treino', 'SGD val.', 'Adam treino', 'Adam val.', 'BFGS treino', 'BFGS val.');
xlabel('Epoch-equivalents'); ylabel('MSE (escala normalizada)');
title('Teste: Concrete, rede A (seed 1)');
L.save_plot(f, 'teste_treino_concrete_A');
close(f);


%% ===== PASSO 6: TUNING DA LEARNING RATE =====
% Orcamento comum a todos os algoritmos e a todo o estudo (epoch-equivalents).
% (o mini-batch de 32 e uma constante dentro do ann_lib, igual no GD e no Adam)
EPOCHS           = 500;
N_REPEATS_TUNING = 5;
% Grelhas logaritmicas (7 valores, passo de meia decada). O Adam normaliza o
% passo por sqrt(v), por isso a sua grelha esta uma decada abaixo da do SGD.
LR_GRIDS.sgd  = 10 .^ (-3.5 : 0.5 : -0.5);      % 3.2e-4 ... 3.2e-1
LR_GRIDS.adam = 10 .^ (-4.5 : 0.5 : -1.5);      % 3.2e-5 ... 3.2e-2
METHODS    = {'sgd', 'adam'};
RUN_TUNING = false;   % true = refaz o tuning (~1 h); false = usa tuning.mat se existir

if ~RUN_TUNING && exist('tuning.mat', 'file')
  load('tuning.mat', 'TUNE_C', 'TUNE_M');
  fprintf('\n=== TUNING: carregado de tuning.mat ===\n');
else
  fprintf('\n=== TUNING: Concrete ===\n');
  TUNE_C = L.tune_all_architectures(Dc, ARCHS, LR_GRIDS, N_REPEATS_TUNING, EPOCHS);
  fprintf('\n=== TUNING: Melbourne ===\n');
  TUNE_M = L.tune_all_architectures(Dm, ARCHS, LR_GRIDS, N_REPEATS_TUNING, EPOCHS);
  save('tuning.mat', 'TUNE_C', 'TUNE_M', 'LR_GRIDS', 'EPOCHS', 'N_REPEATS_TUNING', '-v7');
end

% Se a learning rate escolhida ficar numa ponta da grelha, o minimo pode estar
% fora dela: alarga-se a grelha nesse sentido, meia decada de cada vez (no
% maximo 2 valores extra), e so se treinam os valores novos.
TUNES = {TUNE_C, TUNE_M};
MAX_EXTRA_VALUES = 2;
tuning_changed = false;
for k = 1:2
  for a = 1:3
    for m = 1:2
      T = TUNES{k}(a).(METHODS{m});
      while T.at_grid_edge && T.n_extra < MAX_EXTRA_VALUES
        if T.i_best == numel(T.learning_rates)
          new_lr = T.learning_rates(end) * 10^0.5;   % alarga para cima
        else
          new_lr = T.learning_rates(1) / 10^0.5;     % alarga para baixo
        end
        fprintf('%s %s %s: eta = %.2e no limite da grelha -> testar %.2e\n', DATASET_NAMES{k}, ARCHS(a), upper(METHODS{m}), T.best_learning_rate, new_lr);
        T = L.extend_tuning_grid(T, DATASETS{k}, new_lr, EPOCHS);
        tuning_changed = true;
      end
      TUNES{k}(a).(METHODS{m}) = T;
    end
  end
end
if tuning_changed
  TUNE_C = TUNES{1}; TUNE_M = TUNES{2};
  save('tuning.mat', 'TUNE_C', 'TUNE_M', 'LR_GRIDS', 'EPOCHS', 'N_REPEATS_TUNING', '-v7');
end

% Tabela: mediana [Q1, Q3] da melhor perda de validacao para cada learning rate
% (linhas = uniao das grelhas das 3 redes; '-' = valor nao testado nessa rede)
for k = 1:2
  for m = 1:2
    fprintf('\n%s - %s: mediana [Q1, Q3] da melhor perda de validacao (%d rep.)\n', DATASET_NAMES{k}, upper(METHODS{m}), N_REPEATS_TUNING);
    fprintf('%10s', 'eta'); fprintf('%26s', 'A', 'B', 'C'); fprintf('\n');
    all_lrs = unique([TUNES{k}(1).(METHODS{m}).learning_rates, TUNES{k}(2).(METHODS{m}).learning_rates, TUNES{k}(3).(METHODS{m}).learning_rates]);
    for lr = all_lrs
      fprintf('%10.2e', lr);
      for a = 1:3
        T = TUNES{k}(a).(METHODS{m});
        i = find(abs(T.learning_rates - lr) < 1e-12 * lr);
        if isempty(i)
          fprintf('%26s', '-');
          continue;
        end
        chosen_mark   = repmat('*', 1, i == T.i_best);
        diverged_mark = repmat('!', 1, any(T.diverged(i, :)));
        fprintf('   %.4f [%.4f, %.4f]%s%s', T.median(i), T.q25(i), T.q75(i), diverged_mark, [chosen_mark repmat(' ', 1, i ~= T.i_best)]);
      end
      fprintf('\n');
    end
  end
end
fprintf('(* = escolhido, ! = pelo menos uma repeticao divergiu)\n');

% Learning rates escolhidas (usadas nas experiencias finais)
%   LR_SELECTED(k, a).sgd / .adam   k = 1 Concrete, 2 Melbourne; a = 1..3 (A, B, C)
fprintf('\n=== LEARNING RATES ESCOLHIDAS ===\n');
for k = 1:2
  for a = 1:3
    T_gd = TUNES{k}(a).sgd;
    T_adam = TUNES{k}(a).adam;
    fprintf('%-9s %s: SGD eta = %.2e%s | Adam eta = %.2e%s\n', DATASET_NAMES{k}, ARCHS(a), T_gd.best_learning_rate,   repmat(' (limite da grelha!)', 1, T_gd.at_grid_edge), T_adam.best_learning_rate, repmat(' (limite da grelha!)', 1, T_adam.at_grid_edge));
    LR_SELECTED(k, a).sgd  = T_gd.best_learning_rate;
    LR_SELECTED(k, a).adam = T_adam.best_learning_rate;
  end
end

% BFGS nao tem learning rate: definicoes usadas
fprintf('\nBFGS: H0 = I (reescalada por s''y/y''y apos o 1.o passo); pesquisa linear\n');
fprintf('  backtracking de Armijo c1 = 1e-4, rho = 0.5, ate 20 tentativas, passo inicial 1;\n');
fprintf('  para com ||g||_inf < 1e-6 ou ao fim de %d avaliacoes do gradiente completo.\n', EPOCHS);

f = L.plot_tuning(TUNE_C, ARCHS, METHODS, 'Concrete');
L.save_plot(f, 'tuning_concrete'); close(f);
f = L.plot_tuning(TUNE_M, ARCHS, METHODS, 'Melbourne');
L.save_plot(f, 'tuning_melbourne'); close(f);


%% ===== PASSO 7: EXPERIENCIAS FINAIS =====
% 2 datasets x 3 redes x 3 algoritmos, 30 runs cada (seeds 1..30), com as
% learning rates do passo 6 e o mesmo orcamento de EPOCHS epoch-equivalents.
% Na run k os 3 algoritmos partem dos mesmos pesos (comparacao emparelhada).
% O teste e usado aqui pela primeira e unica vez.
SEEDS           = 1:30;
ALGORITHMS      = {'sgd', 'adam', 'bfgs'};
ALGORITHM_NAMES = {'Mini-batch GD', 'Adam', 'BFGS'};
RUN_EXPERIMENTS = false;  % true = refaz tudo (~1 h); false = usa resultados.mat se existir

if ~RUN_EXPERIMENTS && exist('resultados.mat', 'file')
  load('resultados.mat', 'RESULTS_C', 'RESULTS_M');
  fprintf('\n=== EXPERIENCIAS: carregado de resultados.mat ===\n');
else
  fprintf('\n=== EXPERIENCIAS: Concrete (%d runs) ===\n', numel(SEEDS));
  RESULTS_C = L.run_experiments(Dc, ARCHS, LR_SELECTED(1, :), EPOCHS, SEEDS);
  fprintf('\n=== EXPERIENCIAS: Melbourne (%d runs) ===\n', numel(SEEDS));
  RESULTS_M = L.run_experiments(Dm, ARCHS, LR_SELECTED(2, :), EPOCHS, SEEDS);
  save('resultados.mat', 'RESULTS_C', 'RESULTS_M', 'SEEDS', 'EPOCHS', 'LR_SELECTED', '-v7');
end
RESULTS = {RESULTS_C, RESULTS_M};
UNITS   = {'MPa', 'C'};

% Resumo rapido (as tabelas completas do enunciado sao feitas no passo 8)
for k = 1:2
  fprintf('\n%s - RMSE de teste (%s), media +- desvio das %d runs\n', DATASET_NAMES{k}, UNITS{k}, numel(SEEDS));
  fprintf('%-6s', 'Rede'); fprintf('%24s', ALGORITHM_NAMES{:}); fprintf('\n');
  for a = 1:3
    fprintf('%-6s', ARCHS(a));
    for j = 1:3
      E = RESULTS{k}(a).(ALGORITHMS{j});
      fprintf('%13.3f +- %6.3f%s', mean(E.test_RMSE), std(E.test_RMSE), repmat('!', 1, any(E.diverged)));
    end
    fprintf('\n');
  end
end
fprintf('(! = pelo menos uma run divergiu)\n');


%% ===== PASSO 8: RESULTADOS =====
% Tudo a partir de resultados.mat (nao treina nada).

% --- Modelos de referencia (no TESTE, unidades originais)
y_test_m = L.invert_scaler(Dm.yte, Dm.Sy);
REFS_C(1).name    = 'Regressão linear';
REFS_C(1).metrics = L.fit_linear_model(Dc).metrics;
REFS_M(1).name    = 'Persistência T(t+1) = T(t)';
REFS_M(1).metrics = L.regression_metrics(y_test_m, Dm.persist(Dm.idx.te));
REFS_M(2).name    = sprintf('AR linear (p = %d + sin/cos)', P);
REFS_M(2).metrics = L.fit_linear_model(Dm).metrics;
REFS = {REFS_C, REFS_M};
fprintf('\n=== MODELOS DE REFERENCIA (teste) ===\n');
for k = 1:2
  for i = 1:numel(REFS{k})
    M = REFS{k}(i).metrics;
    fprintf('%-9s %-28s RMSE %.3f %s | MAE %.3f | R2 %.3f\n', DATASET_NAMES{k}, REFS{k}(i).name, M.RMSE, UNITS{k}, M.MAE, M.R2);
  end
end

% --- Tabelas resumo (na consola e em figures/tabela_<dataset>.png)
for k = 1:2
  fprintf('\n=== TABELA RESUMO: %s (teste, %d runs) ===\n', DATASET_NAMES{k}, numel(SEEDS));
  txt = L.print_summary_table(RESULTS{k}, ARCHS, ALGORITHM_NAMES, UNITS{k}, REFS{k});
  f = L.plot_summary_table(txt, sprintf('%s: resultados de teste (%d runs)', DATASET_NAMES{k}, numel(SEEDS)));
  L.save_plot(f, ['tabela_' lower(DATASET_NAMES{k})]); close(f);
end

% --- Curvas de treino: 6 figuras em epoch-equivalents + 6 em funcao do tempo
for k = 1:2
  for a = 1:3
    name = sprintf('%s, rede %s (%s)', DATASET_NAMES{k}, ARCHS(a), ARCH_NAMES{a});
    file = sprintf('%s_%s', lower(DATASET_NAMES{k}), ARCHS(a));
    f = L.plot_training_curves(RESULTS{k}(a), ALGORITHM_NAMES, name, 'epochs');
    L.save_plot(f, ['curvas_' file]); close(f);
    f = L.plot_training_curves(RESULTS{k}(a), ALGORITHM_NAMES, name, 'time');
    L.save_plot(f, ['curvas_tempo_' file]); close(f);
  end
end

% --- Box plots do RMSE de teste (9 combinacoes por dataset)
for k = 1:2
  f = L.plot_boxplot(RESULTS{k}, ARCHS, ALGORITHM_NAMES, UNITS{k}, REFS{k}, sprintf('%s: RMSE de teste nas %d runs', DATASET_NAMES{k}, numel(SEEDS)));
  L.save_plot(f, ['boxplot_' lower(DATASET_NAMES{k})]); close(f);
end

% --- Graficos de previsao: combinacao com a melhor validacao media e a sua
%     run de RMSE de teste mediano (representativa)
fprintf('\n=== GRAFICOS DE PREVISAO ===\n');
for k = 1:2
  [a, alg, run_k] = L.pick_example_run(RESULTS{k});
  E = RESULTS{k}(a).(alg);
  label = sprintf('%s, rede %s, %s, run %d', DATASET_NAMES{k}, ARCHS(a), ALGORITHM_NAMES{strcmp(ALGORITHMS, alg)}, SEEDS(run_k));
  fprintf('%s: RMSE de teste %.3f %s (mediana da combinacao)\n', label, E.test_RMSE(run_k), UNITS{k});
  y_true = RESULTS{k}(a).test_true;
  y_pred = E.test_pred(:, run_k);
  if k == 1
    f = L.plot_predictions_static(y_true, y_pred, UNITS{k}, label);
  else
    f = L.plot_predictions_series(Dm.dates_target(Dm.idx.te), y_true, y_pred, Dm.persist(Dm.idx.te), UNITS{k}, label, 90);
  end
  L.save_plot(f, ['previsao_' lower(DATASET_NAMES{k})]); close(f);
end
