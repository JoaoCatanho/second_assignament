function L = ann_lib()
L.load_concrete = @load_concrete;
L.load_melbourne = @load_melbourne
L.describe = @describe
L.check_series = @check_series
L.plot_histograms = @plot_histograms
L.save_plot = @save_plot
L.plot_correlation_matrix = @plot_correlation_matrix;
L.plot_scatter_vs_y = @plot_scatter_vs_y;
L.autocorrelation = @autocorrelation
L.plot_melbourne_eda = @plot_melbourne_eda
L.concrete_features = @concrete_features;
L.fill_gaps = @fill_gaps;
L.pacf = @pacf;
L.make_lags = @make_lags;
L.split_chrono = @split_chrono;
L.choose_window = @choose_window;
L.split_random = @split_random;
L.fit_scaler    = @fit_scaler;
L.apply_scaler  = @apply_scaler;
L.invert_scaler = @invert_scaler;
  L.build_D = @build_D;
% ----- fase 5: rede neuronal ----- %
L.architecture_sizes = @architecture_sizes;   % tamanhos das camadas de A, B e C
L.count_params       = @count_params;         % numero de pesos + biases
L.init_params        = @init_params;          % Glorot uniforme com seed
L.activation         = @activation;           % tanh / linear
L.activation_deriv   = @activation_deriv;     % derivada a partir da saida
L.unpack_params      = @unpack_params;        % theta -> W{k}, b{k}
L.network_forward    = @network_forward;      % previsao + ativacoes (para o backprop)
L.network_output     = @network_output;       % so a previsao
L.loss_grad          = @loss_grad;            % MSE e gradiente (backprop)
L.train_minibatch_gd = @train_minibatch_gd;   % mini-batch gradient descent
L.train_adam         = @train_adam;           % Adam
L.train_bfgs         = @train_bfgs;           % BFGS
L.regression_metrics = @regression_metrics;   % MSE, RMSE, MAE, R^2
L.evaluate_model     = @evaluate_model;       % metricas em MPa / graus C
L.gradient_check     = @gradient_check;       % backprop vs diferencas finitas
% ----- fase 6: tuning da learning rate ----- %
L.quantiles              = @quantiles;              % quartis sem toolbox
L.tune_learning_rate     = @tune_learning_rate;     % grelha x repeticoes
L.tune_all_architectures = @tune_all_architectures; % A, B, C x sgd, adam
L.extend_tuning_grid     = @extend_tuning_grid;     % acrescenta valores a grelha
L.plot_tuning            = @plot_tuning;            % figura do tuning
% ----- fase 7: experiencias finais ----- %
L.run_experiments        = @run_experiments;        % 3 redes x 3 algoritmos x 30 runs
% ----- fase 8: resultados ----- %
L.fit_linear_model       = @fit_linear_model;       % referencia: regressao / AR linear
L.plot_training_curves   = @plot_training_curves;   % mediana e IQR das 30 runs
L.print_summary_table    = @print_summary_table;    % tabela 3x3 na consola
L.plot_summary_table     = @plot_summary_table;     % texto da tabela numa figura (PNG)
L.plot_boxplot           = @plot_boxplot;           % box plots feitos a mao
L.pick_example_run       = @pick_example_run;       % combinacao e run a mostrar
L.plot_predictions_static = @plot_predictions_static;  % Concrete: previsto vs medido
L.plot_predictions_series = @plot_predictions_series;  % Melbourne: serie de teste
% ... one handle per library function
end

% ------ fase 1 ------- %
function C = load_concrete(path)
  txt = fileread(path);
  lines = regexp(txt, '\r?\n', 'split'); 
  lines = lines(2:end); % salta o cabeçalho
  lines = lines(~cellfun(@isempty, strtrim(lines))); % tira as linhas vazias

  if any(lines{1} == ';')                        % formato PT: (;)separa, (,)decimal
    lines = strrep(lines, ',', '.');
    lines = strrep(lines, ';', ',');
  end
  M = zeros(numel(lines), 9);

  for i = 1:numel(lines) % tira os espaços
    v = sscanf(strrep(lines{i}, ' ', ''), '%f,');
    if numel(v) ~= 9, error('Linha %d do CSV nao tem 9 valores', i + 1); end # se não tiver 9 numeros para
    M(i, :) = v';
  end
  C.X = M(:, 1:8);
  C.y = M(:, 9);
  C.names  = {'Cement','Slag','FlyAsh','Water','Superplasticizer', ...
              'CoarseAgg','FineAgg','Age'};
  C.units  = {'kg/m3','kg/m3','kg/m3','kg/m3','kg/m3','kg/m3','kg/m3','dias'};
  C.target = 'Strength';
  C.target_unit = 'MPa';
end

function S = load_melbourne(path)
% Le o CSV de Melbourne: "Date","Temp" (datas yyyy-mm-dd).
  fid = fopen(path, 'r');

  if fid < 0, error('Nao encontrei %s', path); end

  c = textscan(fid, '%s %s', 'Delimiter', ',', 'HeaderLines', 1); % lê como texto porque há 3 valores com "?"
  fclose(fid);

  d = strrep(c{1}, '"', ''); % vai tirar as aspas
  t = strrep(c{2}, '"', '');
  t = regexprep(t, '[^0-9.\-]', '');    % limpa caracteres estranhos (ex. '?')
  ok = ~cellfun(@isempty, regexp(d, '^\d{4}-\d{2}-\d{2}$'));
  d = d(ok); t = t(ok);                  % ignora linhas de rodape / vazias
  S.dates = datenum(d, 'yyyy-mm-dd'); % datas em numeros
  S.y     = str2double(t);
  S.target = 'MinTemp';
  S.target_unit = 'graus C';
end

function describe(X, names, units)
% Tabela de estatisticas descritivas (uma linha por variavel).
  fprintf('%-18s %-7s %9s %9s %9s %9s %9s %5s\n', ...
          'Variavel','Unid.','min','max','media','desvio','mediana','NaN');
  for j = 1:size(X, 2)
    x = X(:, j); ok = ~isnan(x); % para NaN não estragar
    fprintf('%-18s %-7s %9.2f %9.2f %9.2f %9.2f %9.2f %5d\n', names{j}, units{j}, ...
            min(x(ok)), max(x(ok)), mean(x(ok)), std(x(ok)), median(x(ok)), sum(~ok));
  end
end

function info = check_series(dates, y)
% Cobertura temporal, falhas de datas e valores suspeitos da serie.
  dd = diff(dates); % sempre 1
  info.start = datestr(dates(1), 'yyyy-mm-dd');
  info.stop = datestr(dates(end), 'yyyy-mm-dd');
  info.n = numel(y);
  info.n_expected = dates(end) - dates(1) + 1;
  info.gaps = find(dd ~= 1);                 % encontra saltos, datas em falta
  info.n_nan = sum(isnan(y)); % os valores em falta
  info.n_zero = sum(y == 0); % valores a 0
  fprintf('Periodo: %s a %s (%d valores, %d dias no calendario)\n', ...
          info.start, info.stop, info.n, info.n_expected);
  for k = info.gaps(:)'
    fprintf('  Falha: %s -> %s (%d dia(s) em falta)\n', datestr(dates(k),'yyyy-mm-dd'), ...
            datestr(dates(k+1),'yyyy-mm-dd'), dd(k) - 1);
  end
  fprintf('NaN: %d | zeros: %d\n', info.n_nan, info.n_zero);
end

% ----- fase 2 --------- %

% Histograma de cada coluna, um subplot para cada variavel
function fig = plot_histograms(X, names, units, nbins)
  if nargin < 4
    nbins = 30;
  end
  p = size(X, 2);
  nc = ceil(sqrt(p)); nr = ceil(p / nc);
  fig = figure('Position', [50 50 1400 900]);
  for j = 1:p
    subplot(nr, nc, j);
    hist(X(:, j), nbins);
    set(gca, 'FontSize', 8);                                  % letra pequena nos eixos
    lo = min(X(:, j)); hi = max(X(:, j));
    xlim([lo hi]);                                            % eixo do min ao max
    set(gca, 'XTick', round(linspace(lo, hi, 4)));            % so 4 numeros, arredondados
    title(names{j}, 'FontSize', 10);
    xlabel(units{j});
    if mod(j - 1, nc) == 0                                    % so na 1.a coluna
      ylabel('Frequencia');
    end
  end
end

% da save do plot
function save_plot(fig, name)
  if ~exist('figures', 'dir'),
    mkdir('figures');
  end
  print(fig, fullfile('figures', [name '.png']), '-dpng', '-r150');
end

% Matriz de Correlação de Pearson
function [R, fig] = plot_correlation_matrix (X, names) 

  R = corrcoef(X);
  p = size(R,1);
  fig = figure('Position', [100 100 1300 1100]);
  imagesc(R, [-1 1]); colorbar; axis square;
  colormap(jet(64));
  set(gca, 'XTick', 1:p, 'XTickLabel', {}, 'YTick', 1:p, 'YTickLabel', names, 'FontSize', 9);
  for j = 1:p                                 
    text(j, p + 0.7, names{j}, 'Rotation', 45, 'HorizontalAlignment', 'right', 'FontSize', 9);
  end

  for i = 1:p
    for j = 1:p
      text(j, i, sprintf('%.2f', R(i, j)), 'HorizontalAlignment', 'center', 'FontSize', 8);
    end
  end

  title('Matriz de correlação (Pearson)')
end 

function fig = plot_scatter_vs_y(X, y, names, namey) 

  p = size(X, 2);
  nc = ceil(sqrt(p)); nr = ceil(p / nc);
  fig = figure('Position', [50 50 1400 900]);

  for j = 1:p 
    subplot(nr, nc, j);
    plot(X(:, j), y, '.', 'MarkerSize', 4);
    set(gca, 'FontSize', 8);
    r = corrcoef(X(:, j), y);
    r = r(1, 2);
    title(sprintf('%s (r = %.2f)', names{j}, r), 'FontSize', 10);
    xlabel(names{j});
    if mod(j - 1, nc) == 0
      ylabel(namey);
    end
  end 
end

function r = autocorrelation(y, maxlag)

  y = y(:) - mean(y); % ver se o dia esta acima da média ou abaixo ex: +3, -2
  n = numel(y); % quantos dias
  den = sum(y .^2); % a soma dos quadrados
  r = zeros(maxlag + 1, 1);

  for k = 0:maxlag
    r(k+1) = sum(y(1:n-k) .* y(1+k:n)) /den;
  end
end

% Figuras da EDA de Melbourne. Devolve um struct com os numeros-chave.
function E = plot_melbourne_eda(dates, y, maxlag)
  if nargin < 3, 
    maxlag = 730; 
  end
  dv = datevec(dates);
  mon = dv(:, 2);
  doy = floor(dates - datenum(dv(:, 1), 1, 1)) + 1;

% serie completa
  f = figure('Position', [100 100 1100 400]);
  plot(dates, y, '-', 'LineWidth', 0.5); datetick('x', 'yyyy');
  xlabel('Data'); ylabel('T_{min} (C)'); title('Temperatura minima diaria - Melbourne');
  save_plot(f, 'melb_serie'); close(f);

% a distribuição das temperaturas
  f = figure; hist(y, 40);
  xlabel('T_{min} (C)'); ylabel('Frequencia'); title('Distribuicao da temperatura minima');
  save_plot(f, 'melb_hist'); close(f);

% comportamento mensal
  E.month_mean = accumarray(mon, y, [12 1], @mean);
  E.month_std  = accumarray(mon, y, [12 1], @std);
  f = figure; errorbar(1:12, E.month_mean, E.month_std, 'o-');
  set(gca, 'XTick', 1:12); xlim([0.5 12.5]);
  xlabel('Mes'); ylabel('T_{min} (C)'); title('Media mensal (+- 1 desvio padrao)');
  save_plot(f, 'melb_mensal'); close(f);

% ciclo anual
  E.doy_mean = accumarray(doy, y, [366 1], @mean);
  n_doy = accumarray(doy, 1, [366 1]);      % quantos valores ha em cada dia do ano
  E.doy_mean(n_doy == 0) = NaN;              % dias sem dados -> NaN (nao desenha)
  f = figure('Position', [100 100 900 900]); hold on;
  plot(doy, y, '.', 'Color', [0.75 0.75 0.75], 'MarkerSize', 6);
  plot(1:366, E.doy_mean, 'r-', 'LineWidth', 1.5);
  xlim([1 366]); xlabel('Dia do ano'); ylabel('T_{min} (C)');
  legend('Valores diarios', 'Media por dia do ano'); title('Ciclo anual');
  save_plot(f, 'melb_ciclo_anual'); close(f);

% Autocorrelação onde usamos na função 5
  E.acf = autocorrelation(y, maxlag);
  n = numel(y); lim = 1.96 / sqrt(n);
  f = figure('Position', [100 100 900 400]); hold on;
  stem(0:maxlag, E.acf, 'Marker', 'none');
  plot([0 maxlag], [lim lim], 'r--', [0 maxlag], -[lim lim], 'r--');
  xlabel('Desfasamento k (dias)'); ylabel('r(k)'); title('Funcao de autocorrelacao');
  save_plot(f, 'melb_acf'); close(f);

% T(t) contra T(t+1)
  f = figure; plot(y(1:end-1), y(2:end), '.', 'MarkerSize', 4); axis equal;
  r1 = corrcoef(y(1:end-1), y(2:end)); E.r_lag1 = r1(1, 2);
  xlabel('T(t)'); ylabel('T(t+1)'); title(sprintf('T(t) vs T(t+1), r = %.2f', E.r_lag1));
  save_plot(f, 'melb_lag1'); close(f);

% Abrupt changes
  d = diff(y);
  E.diff_std = std(d);
  E.jumps = find(abs(d) > 4 * E.diff_std);
  f = figure('Position', [100 100 1100 350]);
  plot(dates(2:end), d, '-'); hold on;
  plot(dates(1 + E.jumps), d(E.jumps), 'ro');
  datetick('x', 'yyyy'); xlabel('Data'); ylabel('T(t) - T(t-1) (C)');
  title('Variacao diaria (circulos: |variacao| > 4 desvios)');
  save_plot(f, 'melb_variacoes'); close(f);
end

function [X2, names2, units2] = concrete_features(X, names, units)
% Acrescenta log(idade) e razao agua/cimento as 8 entradas originais.
  age    = X(:, 8);
  water  = X(:, 4);
  cement = X(:, 1);
  X2     = [X, log(age), water ./ cement];
  names2 = [names, {'logAge', 'W/C'}];
  units2 = [units, {'log(dias)', '-'}];
end

% 
function [dates2, y2, filled] = fill_gaps(dates, y)
% Insere os dias em falta e preenche-os por interpolacao linear.
  dates2 = (dates(1):dates(end))';
  y2     = interp1(dates, y, dates2, 'linear'); % (dia anterior + dia aseguir)/2 
  filled = ~ismember(dates2, dates);
end

function pc = pacf(y, maxlag)
% Autocorrelacao parcial: para cada k, regressao de y(t) em y(t-1..t-k);
% pacf(k) = coeficiente de y(t-k) (efeito DIRETO do lag k).
  y = y(:) - mean(y);
  n = numel(y);
  pc = zeros(maxlag, 1);
  for k = 1:maxlag
    X = zeros(n - k, k);
    for j = 1:k
      X(:, j) = y(k+1-j : n-j);
    end
    t = y(k+1 : n);
    b = X \ t;
    pc(k) = b(k);
  end
end

function [X, t, idx] = make_lags(y, dates, p)
% Janela de p valores passados + sin/cos do dia do ano (do dia t).
%   linha i:  X = [T(t-p+1) ... T(t)  sin(doy_t)  cos(doy_t)],  alvo = T(t+1)
%   idx(i) = t  (indice do ultimo dia conhecido)
  y = y(:); n = numel(y);
  idx = (p:n-1)';
  X = zeros(numel(idx), p);
  for j = 1:p
    X(:, j) = y(idx - p + j);
  end
  dv  = datevec(dates(idx));
  doy = floor(dates(idx) - datenum(dv(:, 1), 1, 1)) + 1;
  X = [X, sin(2*pi*doy/365.25), cos(2*pi*doy/365.25)];
  t = y(idx + 1);
end

function [itr, iva, ite] = split_chrono(n, f_tr, f_va)
% Particao cronologica: blocos consecutivos, sem baralhar.
  ntr = round(f_tr * n);
  nva = round(f_va * n);
  itr = (1:ntr)';
  iva = (ntr+1 : ntr+nva)';
  ite = (ntr+nva+1 : n)';
end

function [best_p, tab] = choose_window(y, dates, plist, f_tr, f_va, tol)
% Escolhe p com um modelo AR linear (+ sin/cos), avaliado SO na validacao.
% Regra de parcimonia: o MENOR p cujo RMSE fica a menos de tol (0.1%) do melhor.
  if nargin < 6
    tol = 0.001;
  end
  tab  = zeros(numel(plist), 2);
  pmax = max(plist);
  for i = 1:numel(plist)
    [X, t] = make_lags(y, dates, plist(i));
    X = X(pmax - plist(i) + 1:end, :);
    t = t(pmax - plist(i) + 1:end);
    [itr, iva] = split_chrono(numel(t), f_tr, f_va);
    A = [ones(numel(t), 1) X];
    w = A(itr, :) \ t(itr);
    e = A(iva, :) * w - t(iva);
    tab(i, :) = [plist(i), sqrt(mean(e .^ 2))];
  end
  ok = tab(:, 2) <= min(tab(:, 2)) * (1 + tol);
  best_p = tab(find(ok, 1), 1);
end

% Ramdom do csv
function [itr, iva, ite] = split_random(n, f_tr, f_va, seed)
% Particao aleatoria (semente fixa). Devolve indices.
  rand('state', seed);
  perm = randperm(n)';
  ntr = round(f_tr * n);
  nva = round(f_va * n);
  itr = sort(perm(1:ntr));
  iva = sort(perm(ntr+1 : ntr+nva));
  ite = sort(perm(ntr+nva+1 : end));
end

function S = fit_scaler(X)
% Media e desvio de cada coluna (chamar SO com o conjunto de treino).
  S.mu    = mean(X, 1);
  S.sigma = std(X, 0, 1);
  S.sigma(S.sigma == 0) = 1;     % evita divisao por zero
end

function Z = apply_scaler(X, S)
% Normaliza X com as estatisticas guardadas em S.
  Z = (X - S.mu) ./ S.sigma;
end

function X = invert_scaler(Z, S)
% Desfaz a normalizacao (volta as unidades originais).
  X = Z .* S.sigma + S.mu;
end

function D = build_D(X, y, itr, iva, ite, names)
% Normaliza (estatisticas so do treino) e monta o pacote D para o treino.
  D.Sx = fit_scaler(X(itr, :));
  D.Sy = fit_scaler(y(itr));
  D.Xtr = apply_scaler(X(itr, :), D.Sx);  D.ytr = apply_scaler(y(itr), D.Sy);
  D.Xva = apply_scaler(X(iva, :), D.Sx);  D.yva = apply_scaler(y(iva), D.Sy);
  D.Xte = apply_scaler(X(ite, :), D.Sx);  D.yte = apply_scaler(y(ite), D.Sy);
  D.mu_x = D.Sx.mu;  D.sigma_x = D.Sx.sigma;
  D.mu_y = D.Sy.mu;  D.sigma_y = D.Sy.sigma;
  D.idx   = struct('tr', itr, 'va', iva, 'te', ite);
  D.names = names;
  D.d     = size(X, 2);
end

% =========================================================================
%  FASE 5: REDE NEURONAL
% =========================================================================
% Convencoes (as mesmas em todas as funcoes abaixo):
%   layer_sizes = [d n1 n2 ... 1]  numero de neuronios por camada:
%                 d entradas, camadas ocultas (tanh) e 1 saida linear.
%   theta       = vetor coluna com TODOS os parametros da rede:
%                 [W1(:); b1; W2(:); b2; ...]. W{k} tem n_out linhas e
%                 n_in colunas. Um so vetor e o que os otimizadores (e o
%                 BFGS em particular) precisam.
%   X           = n x d, uma amostra por linha; y = n x 1.
%                 Tudo em unidades normalizadas (z-score do treino).
%   Ativacoes: 'tanh' em todas as camadas ocultas, 'linear' na saida.

function layer_sizes = architecture_sizes(d, arch, N)
% Tamanhos das camadas das 3 arquiteturas do enunciado (N = 10).
%   'A' referencia: 1 camada oculta de N
%   'B' larga:      1 camada oculta de 10*N
%   'C' profunda:   10 camadas ocultas de N
  if nargin < 3
    N = 10;
  end
  switch upper(arch)
    case 'A', layer_sizes = [d N 1];
    case 'B', layer_sizes = [d 10*N 1];
    case 'C', layer_sizes = [d N*ones(1, 10) 1];
    otherwise, error('Arquitetura desconhecida: %s', arch);
  end
end

function n = count_params(layer_sizes)
% Numero total de parametros: cada camada tem n_out*n_in pesos + n_out biases.
  n_in  = layer_sizes(1:end-1);
  n_out = layer_sizes(2:end);
  n = sum(n_out .* (n_in + 1));
end

function theta = init_params(layer_sizes, seed)
% Inicializacao de Glorot/Xavier uniforme, igual em todas as arquiteturas:
%   W ~ U[-a, a],  a = sqrt(6 / (n_in + n_out)),   biases = 0.
% A mesma seed da sempre os mesmos pesos (comparacao emparelhada).
  rand('state', seed);                       % gerador com seed fixa
  theta = zeros(count_params(layer_sizes), 1);
  pos = 0;                                   % posicao atual dentro de theta
  for k = 1:numel(layer_sizes) - 1
    n_in  = layer_sizes(k);
    n_out = layer_sizes(k+1);
    limit = sqrt(6 / (n_in + n_out));        % limite de Glorot
    n_weights = n_out * n_in;
    theta(pos+1 : pos+n_weights) = (2 * rand(n_weights, 1) - 1) * limit;  % U[-a, a]
    pos = pos + n_weights + n_out;           % salta os pesos e os biases (ficam 0)
  end
end

function A = activation(name, Z)
% Funcao de ativacao aplicada elemento a elemento.
  switch name
    case 'tanh',   A = tanh(Z);              % camadas ocultas
    case 'linear', A = Z;                    % camada de saida (regressao)
    otherwise, error('Ativacao desconhecida: %s', name);
  end
end

function D = activation_deriv(name, A)
% Derivada da ativacao, calculada a partir da SAIDA A da camada
% (evita voltar a calcular a tanh no backprop).
  switch name
    case 'tanh',   D = 1 - A .^ 2;           % tanh'(z) = 1 - tanh(z)^2
    case 'linear', D = ones(size(A));
    otherwise, error('Ativacao desconhecida: %s', name);
  end
end

function [W, b] = unpack_params(theta, layer_sizes)
% Separa o vetor theta nas matrizes de pesos W{k} e nos biases b{k}.
  n_layers = numel(layer_sizes) - 1;
  W = cell(n_layers, 1);
  b = cell(n_layers, 1);
  pos = 0;
  for k = 1:n_layers
    n_in  = layer_sizes(k);
    n_out = layer_sizes(k+1);
    W{k} = reshape(theta(pos+1 : pos+n_out*n_in), n_out, n_in);
    pos = pos + n_out * n_in;
    b{k} = theta(pos+1 : pos+n_out);
    pos = pos + n_out;
  end
end

function [y_pred, A, W] = network_forward(theta, layer_sizes, X)
% Propagacao para a frente:  Z{k} = W{k} * A{k} + b{k},  A{k+1} = act(Z{k}).
% As amostras ficam em COLUNAS: A{1} = X' (d x n).
% Devolve tambem as ativacoes A (o backprop precisa delas) e os pesos W.
  [W, b] = unpack_params(theta, layer_sizes);
  n_layers = numel(W);
  A = cell(n_layers + 1, 1);
  A{1} = X';                                 % entrada da rede
  for k = 1:n_layers
    Z = bsxfun(@plus, W{k} * A{k}, b{k});    % soma ponderada + bias de cada neuronio
    if k < n_layers
      A{k+1} = activation('tanh', Z);        % camada oculta
    else
      A{k+1} = activation('linear', Z);      % neuronio de saida linear
    end
  end
  y_pred = A{end}';                          % volta a uma coluna (n x 1)
end

function y_pred = network_output(theta, layer_sizes, X)
% So a previsao da rede (sem guardar as ativacoes).
  y_pred = network_forward(theta, layer_sizes, X);
end

function [loss, grad] = loss_grad(theta, layer_sizes, X, y)
% loss = MSE = mean((y_pred - y).^2)  e  grad = d loss / d theta  (backprop).
% Com um so output devolve so a perda (mais rapido: nao faz backprop).
  if nargout < 2
    loss = mean((network_output(theta, layer_sizes, X) - y(:)) .^ 2);
    return;
  end
  [y_pred, A, W] = network_forward(theta, layer_sizes, X);
  n = size(X, 1);
  err = y_pred - y(:);                       % erro de cada amostra
  loss = mean(err .^ 2);
  n_layers = numel(W);
  grad = zeros(size(theta));
  % onde comeca cada camada dentro de theta (mesma ordem do unpack_params)
  offset = [0, cumsum(layer_sizes(2:end) .* (layer_sizes(1:end-1) + 1))];
  dZ = (2 / n) * err';                       % d loss / d Z na saida (1 x n)
  for k = n_layers:-1:1                      % da ultima camada para a primeira
    dW = dZ * A{k}';                         % d loss / d W{k}
    db = sum(dZ, 2);                         % d loss / d b{k}: soma nas amostras
    n_w = numel(dW);
    grad(offset(k)+1 : offset(k)+n_w)           = dW(:);
    grad(offset(k)+n_w+1 : offset(k)+n_w+numel(db)) = db;
    if k > 1
      % erro que passa para a camada anterior (regra da cadeia)
      dZ = (W{k}' * dZ) .* activation_deriv('tanh', A{k});
    end
  end
end

% -------------------------------------------------------------------------
%  TREINO
% -------------------------------------------------------------------------
% Regras comuns aos 3 algoritmos:
%   - recebem os mesmos pesos iniciais theta (comparacao emparelhada);
%   - tem o mesmo orcamento opts.epochs em epoch-equivalents:
%     1 epoca de mini-batches = 1 avaliacao do gradiente no treino completo;
%   - devolvem os parametros com a MENOR perda de validacao vista no treino.
%
% opts tem so o que muda de treino para treino:
%   opts.epochs         orcamento em epoch-equivalents (os 3 algoritmos)
%   opts.learning_rate  eta escolhido no tuning (mini-batch GD e Adam)
%   opts.seed           ordem dos mini-batches (mini-batch GD e Adam)
% Os valores fixos (mini-batch de 32, constantes do Adam, pesquisa linear
% do BFGS) sao constantes dentro da funcao que os usa.
%
% hist (historico devolvido pelos 3 algoritmos):
%   train_loss(e), val_loss(e)  perda (normalizada) apos e epoch-equivalents
%   time_s(e)                   segundos acumulados
%   train_loss_init, val_loss_init   perdas com os pesos iniciais
%   best_val_loss, best_epoch   melhor validacao e quando foi atingida
%   n_grad_evals, elapsed_s     gradientes completos usados e tempo total
%   stop_epoch, diverged, converged

function hist = new_history(budget, train_loss_init, val_loss_init)
  hist.train_loss = nan(budget, 1);
  hist.val_loss   = nan(budget, 1);
  hist.time_s     = nan(budget, 1);
  hist.train_loss_init = train_loss_init;
  hist.val_loss_init   = val_loss_init;
  hist.best_val_loss   = val_loss_init;
  hist.best_epoch      = 0;                  % 0 = os pesos iniciais
  hist.n_grad_evals    = 0;
  hist.elapsed_s       = 0;
  hist.stop_epoch      = budget;
  hist.diverged        = false;
  hist.converged       = false;
end

function [theta_best, hist] = train_minibatch_gd(theta, layer_sizes, Xtr, ytr, Xva, yva, opts)
% Gradiente descendente por mini-batch:  theta <- theta - eta * grad(batch).
% opts: epochs, learning_rate, seed.
  BATCH_SIZE = 32;                           % fixo, igual no Adam
  ytr = ytr(:); yva = yva(:);
  n_train = size(Xtr, 1);
  hist = new_history(opts.epochs, loss_grad(theta, layer_sizes, Xtr, ytr), loss_grad(theta, layer_sizes, Xva, yva));
  theta_best = theta;
  rand('state', opts.seed);                  % ordem dos mini-batches reproduzivel
  start_time = tic;
  for epoch = 1:opts.epochs
    order = randperm(n_train);               % baralha o treino a cada epoca
    for first = 1:BATCH_SIZE:n_train         % percorre os mini-batches
      batch = order(first : min(first + BATCH_SIZE - 1, n_train));
      [~, grad] = loss_grad(theta, layer_sizes, Xtr(batch, :), ytr(batch));
      theta = theta - opts.learning_rate * grad;   % passo na direcao do -gradiente
    end
    [hist, theta_best, diverged] = record_epoch(hist, epoch, theta, theta_best, layer_sizes, Xtr, ytr, Xva, yva, start_time);
    if diverged, break; end
  end
  hist.elapsed_s = toc(start_time);
end

function [theta_best, hist] = train_adam(theta, layer_sizes, Xtr, ytr, Xva, yva, opts)
% Adam: medias moveis do gradiente (m) e do seu quadrado (v), com correcao de vies.
% opts: epochs, learning_rate, seed.
  BATCH_SIZE = 32;                           % fixo, igual no GD
  BETA1   = 0.9;                             % decaimento da media do gradiente
  BETA2   = 0.999;                           % decaimento da media do gradiente^2
  EPSILON = 1e-8;                            % evita a divisao por zero
  ytr = ytr(:); yva = yva(:);
  n_train = size(Xtr, 1);
  hist = new_history(opts.epochs, loss_grad(theta, layer_sizes, Xtr, ytr), loss_grad(theta, layer_sizes, Xva, yva));
  theta_best = theta;
  m = zeros(size(theta));                    % media movel do gradiente
  v = zeros(size(theta));                    % media movel do gradiente ao quadrado
  t = 0;                                     % numero de atualizacoes feitas
  rand('state', opts.seed);                  % ordem dos mini-batches reproduzivel
  start_time = tic;
  for epoch = 1:opts.epochs
    order = randperm(n_train);               % baralha o treino a cada epoca
    for first = 1:BATCH_SIZE:n_train         % percorre os mini-batches
      batch = order(first : min(first + BATCH_SIZE - 1, n_train));
      [~, grad] = loss_grad(theta, layer_sizes, Xtr(batch, :), ytr(batch));
      t = t + 1;
      m = BETA1 * m + (1 - BETA1) * grad;
      v = BETA2 * v + (1 - BETA2) * grad .^ 2;
      m_hat = m / (1 - BETA1 ^ t);           % correcao de vies
      v_hat = v / (1 - BETA2 ^ t);
      theta = theta - opts.learning_rate * m_hat ./ (sqrt(v_hat) + EPSILON);
    end
    [hist, theta_best, diverged] = record_epoch(hist, epoch, theta, theta_best, layer_sizes, Xtr, ytr, Xva, yva, start_time);
    if diverged, break; end
  end
  hist.elapsed_s = toc(start_time);
end

function [hist, theta_best, diverged] = record_epoch(hist, epoch, theta, theta_best, layer_sizes, Xtr, ytr, Xva, yva, start_time)
% Fim de cada epoca do mini-batch GD e do Adam (o papel do evalFun da nnlib2):
% perdas no treino e na validacao, deteta divergencia e guarda o melhor modelo.
  budget = numel(hist.train_loss);
  hist.n_grad_evals = epoch;                 % 1 epoca = 1 gradiente completo
  train_loss = loss_grad(theta, layer_sizes, Xtr, ytr);
  val_loss   = loss_grad(theta, layer_sizes, Xva, yva);
  diverged = ~isfinite(train_loss) || ~isfinite(val_loss);
  if diverged
    % learning rate grande demais: o resto do historico fica Inf
    hist.train_loss(epoch:budget) = Inf;
    hist.val_loss(epoch:budget)   = Inf;
    hist.time_s(epoch:budget)     = toc(start_time);
    hist.diverged   = true;
    hist.stop_epoch = epoch;
    return;
  end
  hist.train_loss(epoch) = train_loss;
  hist.val_loss(epoch)   = val_loss;
  hist.time_s(epoch)     = toc(start_time);
  if val_loss < hist.best_val_loss           % guarda o melhor modelo na validacao
    hist.best_val_loss = val_loss;
    hist.best_epoch    = epoch;
    theta_best         = theta;
  end
end

function [theta_best, hist] = train_bfgs(theta, layer_sizes, Xtr, ytr, Xva, yva, opts)
% BFGS (quasi-Newton) com o treino completo.
%   - H aproxima a INVERSA da Hessiana. Comeca em I e, apos o 1.o passo,
%     e reescalada por (s'y)/(y'y);
%   - direcao: p = -H * grad;
%   - pesquisa linear por backtracking (Armijo): aceita o passo a se
%     loss(theta + a*p) <= loss + c1 * a * grad'*p; senao a <- a * 0.5;
%   - H so e atualizada se s'y > 0 (curvatura positiva), para continuar
%     definida positiva;
%   - cada avaliacao do gradiente completo (incluindo as da pesquisa linear)
%     conta 1 epoch-equivalent. Para com ||grad||_inf < GRAD_TOL ou quando
%     o orcamento acaba.
% opts: epochs (o BFGS nao usa learning_rate nem seed).
  GRAD_TOL         = 1e-6;                   % criterio de paragem
  ARMIJO_C1        = 1e-4;                   % condicao de Armijo
  BACKTRACK_FACTOR = 0.5;                    % o passo e reduzido para metade
  MAX_LINE_SEARCH  = 20;                     % tentativas da pesquisa linear
  ytr = ytr(:); yva = yva(:);
  budget   = opts.epochs;
  n_params = numel(theta);
  start_time = tic;
  [loss, grad] = loss_grad(theta, layer_sizes, Xtr, ytr);
  n_grad_evals = 1;                          % ja gastamos 1 gradiente completo
  hist = new_history(budget, loss, loss_grad(theta, layer_sizes, Xva, yva));
  theta_best = theta;
  H = eye(n_params);                         % inversa da Hessiana (aproximacao)
  H_is_identity = true;
  first_update  = true;
  last_filled   = 0;                         % ultima posicao preenchida em hist
  while n_grad_evals < budget
    if norm(grad, Inf) < GRAD_TOL            % gradiente ~0: chegou a um minimo
      hist.converged = true;
      break;
    end
    direction = -H * grad;
    slope = grad' * direction;               % derivada na direcao (tem de ser < 0)
    if slope >= 0                            % nao desce: volta a descida mais ingreme
      H = eye(n_params); H_is_identity = true;
      direction = -grad;
      slope = -(grad' * grad);
    end
    % ---- pesquisa linear (backtracking com condicao de Armijo)
    step = 1;
    accepted = false;
    for attempt = 1:MAX_LINE_SEARCH
      theta_try = theta + step * direction;
      [loss_try, grad_try] = loss_grad(theta_try, layer_sizes, Xtr, ytr);
      n_grad_evals = n_grad_evals + 1;
      if isfinite(loss_try) && loss_try <= loss + ARMIJO_C1 * step * slope
        accepted = true;
        break;
      end
      if n_grad_evals >= budget, break; end
      step = BACKTRACK_FACTOR * step;
    end
    % ---- atualizacao
    if accepted
      s  = theta_try - theta;                % passo dado nos parametros
      yk = grad_try - grad;                  % variacao do gradiente
      sy = s' * yk;
      if sy > 1e-10 * norm(s) * norm(yk)     % curvatura positiva
        if first_update                      % escala inicial de H
          H = (sy / (yk' * yk)) * eye(n_params);
          first_update = false;
        end
        r  = 1 / sy;
        Hy = H * yk;
        % H <- (I - r s y') H (I - r y s') + r s s'   (forma expandida)
        H = H - r * (s * Hy' + Hy * s') + (r^2 * (yk' * Hy) + r) * (s * s');
        H_is_identity = false;
      end
      theta = theta_try; loss = loss_try; grad = grad_try;
    elseif H_is_identity                     % nem a descida mais ingreme avanca
      hist.converged = true;
    else
      H = eye(n_params); H_is_identity = true;   % tenta de novo com H = I
    end
    % ---- historico: as posicoes gastas nesta iteracao ficam com o estado atual
    val_loss = loss_grad(theta, layer_sizes, Xva, yva);
    filled = last_filled+1 : min(n_grad_evals, budget);
    hist.train_loss(filled) = loss;
    hist.val_loss(filled)   = val_loss;
    hist.time_s(filled)     = toc(start_time);
    last_filled = filled(end);
    if val_loss < hist.best_val_loss
      hist.best_val_loss = val_loss;
      hist.best_epoch    = last_filled;
      theta_best         = theta;
    end
    if hist.converged, break; end
  end
  hist.n_grad_evals = n_grad_evals;
  hist.stop_epoch   = max(last_filled, 1);
  % parou antes do fim do orcamento: o resto do historico fica com o ultimo valor
  if last_filled == 0
    hist.train_loss(1) = loss;
    hist.val_loss(1)   = hist.val_loss_init;
    hist.time_s(1)     = toc(start_time);
    last_filled = 1;
  end
  hist.train_loss(last_filled+1:budget) = hist.train_loss(last_filled);
  hist.val_loss(last_filled+1:budget)   = hist.val_loss(last_filled);
  hist.time_s(last_filled+1:budget)     = hist.time_s(last_filled);
  hist.elapsed_s = toc(start_time);
end

% -------------------------------------------------------------------------
%  METRICAS E VERIFICACAO
% -------------------------------------------------------------------------

function M = regression_metrics(y, y_pred)
% MSE, RMSE, MAE e R^2 (nas unidades em que y e y_pred estiverem).
  y   = y(:);
  err = y_pred(:) - y;
  M.MSE  = mean(err .^ 2);
  M.RMSE = sqrt(M.MSE);
  M.MAE  = mean(abs(err));
  M.R2   = 1 - sum(err .^ 2) / sum((y - mean(y)) .^ 2);
end

function [M, y_pred, y] = evaluate_model(theta, layer_sizes, D, set_name)
% Metricas num conjunto do pacote D ('tr', 'va' ou 'te'), nas UNIDADES
% ORIGINAIS (MPa no Concrete, graus C no Melbourne).
  if nargin < 4, set_name = 'te'; end
  X_set = D.(['X' set_name]);
  y_set = D.(['y' set_name]);
  y_pred = invert_scaler(network_output(theta, layer_sizes, X_set), D.Sy);
  y      = invert_scaler(y_set, D.Sy);
  M = regression_metrics(y, y_pred);
end

function [max_rel_error, rel_norm_error] = gradient_check(theta, layer_sizes, X, y, h)
% Compara o gradiente do backprop com diferencas finitas centrais:
%   grad_num(i) = (loss(theta + h e_i) - loss(theta - h e_i)) / (2h)
%   max_rel_error  = max_i |ga_i - gn_i| / max(|ga_i| + |gn_i|, 1e-12)
%   rel_norm_error = ||ga - gn|| / ||ga + gn||
  if nargin < 5, h = 1e-5; end
  [~, grad_analytic] = loss_grad(theta, layer_sizes, X, y);
  grad_numeric = zeros(size(theta));
  for i = 1:numel(theta)
    theta_plus  = theta; theta_plus(i)  = theta_plus(i)  + h;
    theta_minus = theta; theta_minus(i) = theta_minus(i) - h;
    grad_numeric(i) = (loss_grad(theta_plus, layer_sizes, X, y) - loss_grad(theta_minus, layer_sizes, X, y)) / (2 * h);
  end
  abs_diff = abs(grad_analytic - grad_numeric);
  max_rel_error  = max(abs_diff ./ max(abs(grad_analytic) + abs(grad_numeric), 1e-12));
  rel_norm_error = norm(grad_analytic - grad_numeric) / norm(grad_analytic + grad_numeric);
end

% =========================================================================
%  FASE 6: TUNING DA LEARNING RATE
% =========================================================================
% Resultado de um tuning (struct T), uma linha por learning rate:
%   method              'sgd' (mini-batch GD) ou 'adam'
%   layer_sizes         arquitetura usada
%   learning_rates      valores testados (crescentes)
%   n_repeats           repeticoes por valor
%   best_val_loss       melhor perda de validacao de cada treino (n_lr x n_repeats)
%   best_epoch          epoca em que foi atingida                (n_lr x n_repeats)
%   diverged            o treino divergiu?                      (n_lr x n_repeats)
%   q25, median, q75    quartis de best_val_loss por learning rate
%   mean, std           media e desvio padrao
%   i_best, best_learning_rate   o escolhido (menor mediana)
%   at_grid_edge        o escolhido esta numa ponta da grelha?
%   n_extra             valores acrescentados depois com extend_tuning_grid

function Q = quantiles(X, p)
% Quantis de cada LINHA de X com interpolacao linear (igual ao prctile do
% MATLAB tipo 7). Feito a mao para nao depender de toolboxes; ignora NaN.
%   Q(i, j) = quantil p(j) da linha i
  Q = nan(size(X, 1), numel(p));
  for i = 1:size(X, 1)
    x = sort(X(i, ~isnan(X(i, :))));
    n = numel(x);
    if n == 0, continue; end
    for j = 1:numel(p)
      position = (n - 1) * p(j) + 1;         % posicao fracionaria entre 1 e n
      lower = floor(position);
      upper = min(lower + 1, n);
      Q(i, j) = x(lower) + (position - lower) * (x(upper) - x(lower));
    end
  end
end

function T = tune_learning_rate(D, layer_sizes, method, learning_rates, n_repeats, epochs)
% Treina com cada learning rate n_repeats vezes (cada treino com 'epochs'
% epoch-equivalents) e guarda a melhor perda de validacao de cada treino.
% Repeticao r: pesos init_params(layer_sizes, 100 + r) e mini-batches com
% seed 100 + r (diferentes das seeds 1..30 das experiencias finais).
  T.method         = method;
  T.layer_sizes    = layer_sizes;
  T.learning_rates = learning_rates(:)';
  T.n_repeats      = n_repeats;
  n_lr = numel(learning_rates);
  T.best_val_loss = nan(n_lr, n_repeats);
  T.best_epoch    = nan(n_lr, n_repeats);
  T.diverged      = false(n_lr, n_repeats);
  for i = 1:n_lr
    for r = 1:n_repeats
      theta0 = init_params(layer_sizes, 100 + r);
      opts = struct('epochs', epochs, 'learning_rate', learning_rates(i), 'seed', 100 + r);
      if strcmp(method, 'sgd')
        [~, h] = train_minibatch_gd(theta0, layer_sizes, D.Xtr, D.ytr, D.Xva, D.yva, opts);
      else
        [~, h] = train_adam(theta0, layer_sizes, D.Xtr, D.ytr, D.Xva, D.yva, opts);
      end
      T.best_val_loss(i, r) = h.best_val_loss;
      T.best_epoch(i, r)    = h.best_epoch;
      T.diverged(i, r)      = h.diverged;
    end
  end
  T.n_extra = 0;
  T = summarise_tuning(T);
end

function T = summarise_tuning(T)
% Quartis por learning rate e escolha da que tem a MENOR MEDIANA
% (a mediana nao e arrastada por uma repeticao que falhe).
  q = quantiles(T.best_val_loss, [0.25 0.5 0.75]);
  T.q25    = q(:, 1);
  T.median = q(:, 2);
  T.q75    = q(:, 3);
  T.mean   = mean(T.best_val_loss, 2);
  T.std    = std(T.best_val_loss, 0, 2);
  [~, T.i_best] = min(T.median);
  T.best_learning_rate = T.learning_rates(T.i_best);
  % na ponta da grelha o minimo verdadeiro pode estar fora dela
  T.at_grid_edge = (T.i_best == 1 || T.i_best == numel(T.learning_rates));
end

function T = extend_tuning_grid(T, D, new_learning_rates, epochs)
% Acrescenta valores a um tuning ja feito: so treina os valores novos
% (mesmas repeticoes e seeds) e volta a escolher o melhor.
  U = tune_learning_rate(D, T.layer_sizes, T.method, new_learning_rates, T.n_repeats, epochs);
  [T.learning_rates, order] = sort([T.learning_rates, U.learning_rates]);
  T.best_val_loss = [T.best_val_loss; U.best_val_loss];  T.best_val_loss = T.best_val_loss(order, :);
  T.best_epoch    = [T.best_epoch;    U.best_epoch];     T.best_epoch    = T.best_epoch(order, :);
  T.diverged      = [T.diverged;      U.diverged];       T.diverged      = T.diverged(order, :);
  T.n_extra = T.n_extra + numel(new_learning_rates);
  T = summarise_tuning(T);
end

function TUNE = tune_all_architectures(D, archs, LR_GRIDS, n_repeats, epochs)
% Corre tune_learning_rate para cada arquitetura e cada metodo.
%   LR_GRIDS.sgd, LR_GRIDS.adam = grelhas de learning rates
%   TUNE(a).sgd, TUNE(a).adam   = resultado (struct T) da arquitetura a
  methods = fieldnames(LR_GRIDS);
  for a = 1:numel(archs)
    layer_sizes = architecture_sizes(D.d, archs(a));
    for m = 1:numel(methods)
      start_time = tic;
      T = tune_learning_rate(D, layer_sizes, methods{m}, LR_GRIDS.(methods{m}), n_repeats, epochs);
      TUNE(a).(methods{m}) = T;
      fprintf('  %s %-4s: eta = %.2e | val. mediana %.4f | %.0f s\n', archs(a), methods{m}, T.best_learning_rate, T.median(T.i_best), toc(start_time));
    end
  end
end

function fig = plot_tuning(TUNE, archs, methods, title_prefix)
% Melhor perda de validacao (mediana e IQR das repeticoes) contra a learning
% rate, eixos log. Um grafico por metodo, uma linha por arquitetura; o circulo
% grande marca a escolhida. O eixo vertical faz zoom nos valores sem
% divergencia; os que saem do grafico (divergiram) ficam com um triangulo.
  colors = {'b', 'r', [0 0.6 0]};
  fig = figure('Position', [100 100 1200 450]);
  for m = 1:numel(methods)
    subplot(1, numel(methods), m);
    set(gca, 'XScale', 'log', 'YScale', 'log'); hold on;
    % limites do eixo vertical: dos valores sem nenhuma repeticao divergente
    y_low = Inf; y_high = 0;
    for a = 1:numel(archs)
      T = TUNE(a).(methods{m});
      ok = ~any(T.diverged, 2);
      y_low = min(y_low, min(T.q25));
      if any(ok), y_high = max(y_high, max(T.q75(ok))); end
    end
    y_low = 0.9 * y_low; y_high = 1.1 * y_high;
    line_handles = zeros(1, numel(archs));
    for a = 1:numel(archs)
      T = TUNE(a).(methods{m});
      lr = T.learning_rates;
      line_handles(a) = plot(lr, min(T.median, y_high), 'o-', 'Color', colors{a});
      for i = 1:numel(lr)                    % barra do IQR [Q1, Q3]
        plot([lr(i) lr(i)], [max(T.q25(i), y_low) min(T.q75(i), y_high)], '-', 'Color', colors{a});
        if T.median(i) > y_high              % saiu do grafico: divergiu
          plot(lr(i), y_high / 1.03, '^', 'Color', colors{a}, 'MarkerFaceColor', colors{a});
        end
      end
      plot(T.best_learning_rate, T.median(T.i_best), 'o', 'Color', colors{a}, 'MarkerSize', 14, 'LineWidth', 2);
    end
    ylim([y_low y_high]);
    % 6 marcas com numero (o zoom fica dentro de uma decada e o Octave nao as poe)
    ticks = exp(linspace(log(y_low), log(y_high), 6));
    set(gca, 'YTick', ticks, 'YTickLabel', arrayfun(@(v) sprintf('%.3f', v), ticks, 'UniformOutput', false));
    xlabel('Learning rate \eta'); ylabel('Melhor MSE de validacao (normalizado)');
    title(sprintf('%s - %s', title_prefix, upper(methods{m})));
    legend(line_handles, arrayfun(@(c) ['Rede ' c], archs, 'UniformOutput', false), 'Location', 'northoutside', 'Orientation', 'horizontal');
    grid on;
  end
end

% =========================================================================
%  FASE 7: EXPERIENCIAS FINAIS
% =========================================================================
% Resultado de um dataset: R(a).(alg), com a = 1..3 (A, B, C) e
% alg = 'sgd' (mini-batch GD), 'adam' ou 'bfgs'. Cada coluna e uma run:
%   learning_rate               eta usado (NaN no BFGS)
%   train_loss, val_loss        perda normalizada por epoch-equivalent (epochs x runs)
%   time_s                      segundos acumulados por epoch-equivalent (epochs x runs)
%   train_loss_init, val_loss_init   perdas com os pesos iniciais (1 x runs)
%   best_epoch                  epoca do modelo devolvido (melhor validacao)
%   n_grad_evals, elapsed_s     gradientes completos usados e tempo total
%   diverged                    a run divergiu?
%   test_MSE, test_RMSE, test_MAE, test_R2   no TESTE, em MPa ou graus C
%   test_pred                   previsoes no teste (n_teste x runs), para os graficos
% e ainda R(a).layer_sizes, R(a).n_params e R(a).test_true (valores reais do teste).

function R = run_experiments(D, archs, lr_selected, epochs, seeds)
% Corre as 3 arquiteturas x 3 algoritmos, uma run por seed.
% Comparacao emparelhada: na run k os 3 algoritmos partem dos MESMOS pesos
% init_params(layer_sizes, seeds(k)) e o GD e o Adam usam a mesma ordem de
% mini-batches (seed seeds(k)).
%   lr_selected(a).sgd / .adam = learning rates escolhidas no tuning
  ALGORITHMS = {'sgd', 'adam', 'bfgs'};
  n_runs = numel(seeds);
  for a = 1:numel(archs)
    layer_sizes = architecture_sizes(D.d, archs(a));
    R(a).layer_sizes = layer_sizes;
    R(a).n_params    = count_params(layer_sizes);
    R(a).test_true   = invert_scaler(D.yte, D.Sy);
    for j = 1:numel(ALGORITHMS)              % reserva o espaco dos resultados
      alg = ALGORITHMS{j};
      E.learning_rate   = NaN;
      E.train_loss      = nan(epochs, n_runs);
      E.val_loss        = nan(epochs, n_runs);
      E.time_s          = nan(epochs, n_runs);
      E.train_loss_init = nan(1, n_runs);
      E.val_loss_init   = nan(1, n_runs);
      E.best_epoch      = nan(1, n_runs);
      E.n_grad_evals    = nan(1, n_runs);
      E.elapsed_s       = nan(1, n_runs);
      E.diverged        = false(1, n_runs);
      E.test_MSE  = nan(1, n_runs);  E.test_RMSE = nan(1, n_runs);
      E.test_MAE  = nan(1, n_runs);  E.test_R2   = nan(1, n_runs);
      E.test_pred = nan(numel(D.yte), n_runs);
      if ~strcmp(alg, 'bfgs')
        E.learning_rate = lr_selected(a).(alg);
      end
      R(a).(alg) = E;
    end
    start_time = tic;
    for k = 1:n_runs
      theta0 = init_params(layer_sizes, seeds(k));      % mesmos pesos nos 3
      for j = 1:numel(ALGORITHMS)
        alg  = ALGORITHMS{j};
        opts = struct('epochs', epochs, 'learning_rate', R(a).(alg).learning_rate, 'seed', seeds(k));
        switch alg
          case 'sgd'
            [theta, h] = train_minibatch_gd(theta0, layer_sizes, D.Xtr, D.ytr, D.Xva, D.yva, opts);
          case 'adam'
            [theta, h] = train_adam(theta0, layer_sizes, D.Xtr, D.ytr, D.Xva, D.yva, opts);
          case 'bfgs'
            [theta, h] = train_bfgs(theta0, layer_sizes, D.Xtr, D.ytr, D.Xva, D.yva, opts);
        end
        [M, y_pred] = evaluate_model(theta, layer_sizes, D, 'te');   % teste, unidades reais
        R(a).(alg).train_loss(:, k)   = h.train_loss;
        R(a).(alg).val_loss(:, k)     = h.val_loss;
        R(a).(alg).time_s(:, k)       = h.time_s;
        R(a).(alg).train_loss_init(k) = h.train_loss_init;
        R(a).(alg).val_loss_init(k)   = h.val_loss_init;
        R(a).(alg).best_epoch(k)      = h.best_epoch;
        R(a).(alg).n_grad_evals(k)    = h.n_grad_evals;
        R(a).(alg).elapsed_s(k)       = h.elapsed_s;
        R(a).(alg).diverged(k)        = h.diverged;
        R(a).(alg).test_MSE(k)  = M.MSE;
        R(a).(alg).test_RMSE(k) = M.RMSE;
        R(a).(alg).test_MAE(k)  = M.MAE;
        R(a).(alg).test_R2(k)   = M.R2;
        R(a).(alg).test_pred(:, k) = y_pred;
      end
    end
    fprintf('  rede %s: %d runs x 3 algoritmos em %.0f s\n', archs(a), n_runs, toc(start_time));
  end
end

% =========================================================================
%  FASE 8: RESULTADOS
% =========================================================================
% Cores e nomes iguais em todas as figuras: GD azul, Adam vermelho, BFGS verde.

function M = fit_linear_model(D)
% Modelo de referencia linear, ajustado por minimos quadrados no TREINO e
% avaliado no TESTE (unidades originais). Com as entradas do Concrete e a
% regressao linear; com as do Melbourne (mesma janela p = 7 + sin/cos) e o
% modelo AR linear pedido no enunciado.
  A_train = [ones(size(D.Xtr, 1), 1), D.Xtr];   % coluna de 1 = termo independente
  M.weights = A_train \ D.ytr;                  % minimos quadrados
  y_pred_scaled = [ones(size(D.Xte, 1), 1), D.Xte] * M.weights;
  M.test_pred = invert_scaler(y_pred_scaled, D.Sy);
  M.test_true = invert_scaler(D.yte, D.Sy);
  M.metrics   = regression_metrics(M.test_true, M.test_pred);
end

function fig = plot_training_curves(R_arch, algorithm_names, title_text, x_axis)
% Perda de treino (esquerda) e de validacao (direita) dos 3 algoritmos:
% linha = mediana das runs, faixa = IQR [Q1, Q3]; eixo vertical log.
%   x_axis = 'epochs' -> epoch-equivalents (0 = pesos iniciais)
%            'time'   -> segundos (mediana das runs)
  ALGORITHMS = {'sgd', 'adam', 'bfgs'};
  colors = {[0 0.3 0.9], [0.85 0.15 0.1], [0 0.6 0]};
  panels = {'train', 'val'};
  panel_titles = {'Treino', 'Validacao'};
  fig = figure('Position', [100 100 1300 480]);
  for p = 1:2
    subplot(1, 2, p);
    set(gca, 'YScale', 'log'); hold on;
    handles = zeros(1, 3);
    y_low = Inf; y_high = 0;                 % limites do eixo vertical
    for j = 1:3
      E = R_arch.(ALGORITHMS{j});
      loss = [E.([panels{p} '_loss_init']); E.([panels{p} '_loss'])];   % (epochs+1) x runs
      Q = quantiles(loss, [0.25 0.5 0.75]);
      if strcmp(x_axis, 'time')
        x = [0; median(E.time_s, 2)];
      else
        x = (0:size(E.train_loss, 1))';
      end
      ok = all(isfinite(Q), 2) & Q(:, 1) > 0;   % a faixa so com valores validos
      fill([x(ok); flipud(x(ok))], [Q(ok, 1); flipud(Q(ok, 3))], colors{j}, 'FaceAlpha', 0.18, 'EdgeColor', 'none');
      handles(j) = plot(x, Q(:, 2), '-', 'Color', colors{j}, 'LineWidth', 1.4);
      y_low  = min(y_low,  min(Q(ok, 1)));
      y_high = max(y_high, max(Q(ok, 3)));
    end
    ylim([0.8 * y_low, 1.25 * y_high]);      % sem decadas vazias
    ticks = exp(linspace(log(0.8 * y_low), log(1.25 * y_high), 6));   % marcas com numero
    set(gca, 'YTick', ticks, 'YTickLabel', arrayfun(@(v) sprintf('%.3g', v), ticks, 'UniformOutput', false));
    grid on;
    if strcmp(x_axis, 'time')
      xlabel('Tempo de treino (s, mediana das runs)');
    else
      xlabel('Epoch-equivalents');
    end
    ylabel('MSE (escala normalizada)');
    title(sprintf('%s - %s', title_text, panel_titles{p}));
    legend(handles, algorithm_names);
  end
end

function S = summary_stats(values, lower_is_better)
% Media, desvio, mediana, melhor e pior de um vetor de 30 runs.
  S.mean = mean(values);  S.std = std(values);  S.median = median(values);
  if lower_is_better
    S.best = min(values); S.worst = max(values);
  else
    S.best = max(values); S.worst = min(values);
  end
end

function txt = print_summary_table(R, archs, algorithm_names, unit, references)
% Tabela 3x3 (rede x algoritmo) com RMSE e R^2 de teste das runs:
% media +- desvio, mediana, melhor e pior, e tempo medio de treino.
% references(i).name / .metrics = modelos de referencia (linhas no fim).
% Imprime na consola e devolve o mesmo texto (para plot_summary_table).
  ALGORITHMS = {'sgd', 'adam', 'bfgs'};
  txt = sprintf('%-5s %-14s | %-16s %7s %7s %7s | %-15s %6s %6s %6s | %8s\n', 'Rede', 'Algoritmo', ['RMSE (' unit ')'], 'mediana', 'melhor', 'pior', 'R2', 'median', 'melhor', 'pior', 'tempo(s)');
  for a = 1:numel(archs)
    for j = 1:3
      E = R(a).(ALGORITHMS{j});
      r = summary_stats(E.test_RMSE, true);
      q = summary_stats(E.test_R2, false);
      txt = [txt, sprintf('%-5s %-14s | %6.3f +- %5.3f  %7.3f %7.3f %7.3f | %5.3f +- %5.3f %6.3f %6.3f %6.3f | %8.1f\n', archs(a), algorithm_names{j}, r.mean, r.std, r.median, r.best, r.worst, q.mean, q.std, q.median, q.best, q.worst, mean(E.elapsed_s))];
    end
  end
  txt = [txt, sprintf('Referencias:\n')];
  for i = 1:numel(references)
    txt = [txt, sprintf('  %-30s RMSE %6.3f %s | R2 %5.3f\n', references(i).name, references(i).metrics.RMSE, unit, references(i).metrics.R2)];
  end
  fprintf('%s', txt);
end

function fig = plot_summary_table(txt, title_text)
% Mostra numa figura o texto da tabela (letra monoespacada, como na consola),
% para se poder guardar em PNG com save_plot.
  n_lines = sum(txt == sprintf('\n')) + 2;          % linhas da tabela + titulo
  height = 28 * n_lines + 20;                       % ~28 px por linha
  fig = figure('Position', [100 100 1150 height], 'Color', 'w');
  axes('Position', [0 0 1 1], 'Visible', 'off', 'XLim', [0 1], 'YLim', [0 height]);
  text(0.01, height - 8, title_text, 'FontWeight', 'bold', 'FontSize', 11, 'VerticalAlignment', 'top');
  text(0.01, height - 38, txt, 'FontName', 'Courier', 'FontSize', 9, 'VerticalAlignment', 'top', 'Interpreter', 'none');
end

function fig = plot_boxplot(R, archs, algorithm_names, unit, references, title_text)
% Box plots do RMSE de teste das 9 combinacoes, feitos a mao (sem toolbox):
%   caixa = [Q1, Q3], traco = mediana, bigodes = pontos mais extremos dentro
%   de 1.5*IQR, circulos = outliers. Linhas tracejadas = modelos de referencia.
  ALGORITHMS = {'sgd', 'adam', 'bfgs'};
  colors = {[0 0.3 0.9], [0.85 0.15 0.1], [0 0.6 0]};
  BOX_WIDTH = 0.6;
  fig = figure('Position', [100 100 1000 500]); hold on;
  handles = zeros(1, 3);
  for a = 1:numel(archs)
    for j = 1:3
      values = R(a).(ALGORITHMS{j}).test_RMSE(:)';
      x = (a - 1) * 4 + j;                   % 3 caixas por rede, com espaco entre redes
      q = quantiles(values, [0.25 0.5 0.75]);
      box_iqr = q(3) - q(1);
      inside = values(values >= q(1) - 1.5 * box_iqr & values <= q(3) + 1.5 * box_iqr);
      whisker_low = min(inside); whisker_high = max(inside);
      outliers = values(values < whisker_low | values > whisker_high);
      left = x - BOX_WIDTH / 2; right = x + BOX_WIDTH / 2;
      handles(j) = fill([left right right left], [q(1) q(1) q(3) q(3)], colors{j}, 'FaceAlpha', 0.25, 'EdgeColor', colors{j});
      plot([left right], [q(2) q(2)], '-', 'Color', colors{j}, 'LineWidth', 2);   % mediana
      plot([x x], [q(3) whisker_high], '-', 'Color', colors{j});                   % bigode de cima
      plot([x x], [whisker_low q(1)], '-', 'Color', colors{j});                    % bigode de baixo
      plot([x - 0.15, x + 0.15], [whisker_high whisker_high], '-', 'Color', colors{j});
      plot([x - 0.15, x + 0.15], [whisker_low whisker_low], '-', 'Color', colors{j});
      if ~isempty(outliers)
        plot(x * ones(size(outliers)), outliers, 'o', 'Color', colors{j});
      end
    end
  end
  x_end = numel(archs) * 4;
  ref_styles = {'--', ':', '-.'};
  ref_handles = zeros(1, numel(references));
  for i = 1:numel(references)                % referencias como linhas horizontais
    v = references(i).metrics.RMSE;
    ref_handles(i) = plot([0.3 x_end - 0.3], [v v], ref_styles{i}, 'Color', [0.2 0.2 0.2], 'LineWidth', 1.2);
  end
  xlim([0.3 x_end - 0.3]);
  set(gca, 'XTick', 2:4:x_end, 'XTickLabel', arrayfun(@(c) ['Rede ' c], archs, 'UniformOutput', false));
  ylabel(sprintf('RMSE de teste (%s)', unit));
  title(title_text);
  legend([handles ref_handles], [algorithm_names, {references.name}], 'Location', 'northoutside', 'Orientation', 'horizontal');
  grid on;
end

function [a_best, alg_best, k_example] = pick_example_run(R)
% Escolhe o que mostrar nos graficos de previsao, sem usar o teste para escolher:
%   combinacao = a de menor media da MELHOR perda de validacao das runs;
%   run        = a de RMSE de teste MEDIANO dessa combinacao (representativa,
%                nem a melhor nem a pior).
  ALGORITHMS = {'sgd', 'adam', 'bfgs'};
  best_score = Inf;
  for a = 1:numel(R)
    for j = 1:3
      score = mean(min(R(a).(ALGORITHMS{j}).val_loss, [], 1));
      if score < best_score
        best_score = score; a_best = a; alg_best = ALGORITHMS{j};
      end
    end
  end
  [~, order] = sort(R(a_best).(alg_best).test_RMSE);
  k_example = order(ceil(numel(order) / 2));
end

function fig = plot_predictions_static(y_true, y_pred, unit, title_text)
% Concrete: previsto contra medido (linha y = x = previsao perfeita) e
% histograma dos residuos (medido - previsto).
  residuals = y_true - y_pred;
  M = regression_metrics(y_true, y_pred);
  fig = figure('Position', [100 100 1200 480]);
  subplot(1, 2, 1);
  plot(y_true, y_pred, 'o', 'MarkerSize', 4); hold on;
  limits = [min([y_true; y_pred]) max([y_true; y_pred])];
  plot(limits, limits, 'k--');
  axis equal; xlim(limits); ylim(limits); grid on;
  xlabel(sprintf('Medido (%s)', unit)); ylabel(sprintf('Previsto (%s)', unit));
  title(sprintf('%s (RMSE %.2f %s, R^2 %.3f)', title_text, M.RMSE, unit, M.R2));
  subplot(1, 2, 2);
  hist(residuals, 25); grid on;
  xlabel(sprintf('Residuo = medido - previsto (%s)', unit)); ylabel('Frequencia');
  title(sprintf('Residuos (media %.2f, desvio %.2f)', mean(residuals), std(residuals)));
end

function fig = plot_predictions_series(dates, y_true, y_pred, y_persist, unit, title_text, zoom_days)
% Melbourne: observado e previsto em todo o periodo de teste, uma janela com
% zoom (primeiros zoom_days dias, com a persistencia para comparar) e o
% histograma dos residuos.
  residuals = y_true - y_pred;
  M = regression_metrics(y_true, y_pred);
  fig = figure('Position', [100 100 1300 800]);
  subplot(2, 2, [1 2]);
  plot(dates, y_true, '-', 'Color', [0.6 0.6 0.6]); hold on;
  plot(dates, y_pred, '-', 'Color', [0.85 0.15 0.1]);
  datetick('x', 'mmm yyyy'); grid on; xlim([dates(1) dates(end)]);
  ylabel(sprintf('T_{min} (%s)', unit));
  legend('Observado', 'Previsto pela rede');
  title(sprintf('%s: periodo de teste (RMSE %.2f %s, R^2 %.3f)', title_text, M.RMSE, unit, M.R2));
  subplot(2, 2, 3);
  w = 1:min(zoom_days, numel(dates));
  plot(dates(w), y_true(w), 'o-', 'Color', [0.4 0.4 0.4], 'MarkerSize', 3); hold on;
  plot(dates(w), y_pred(w), '-', 'Color', [0.85 0.15 0.1], 'LineWidth', 1.4);
  plot(dates(w), y_persist(w), ':', 'Color', [0 0.3 0.9]);
  datetick('x', 'dd mmm'); grid on; xlim([dates(w(1)) dates(w(end))]);
  ylabel(sprintf('T_{min} (%s)', unit));
  legend('Observado', 'Rede', 'Persistencia', 'Location', 'southoutside', 'Orientation', 'horizontal');
  title(sprintf('Zoom: primeiros %d dias do teste', numel(w)));
  subplot(2, 2, 4);
  hist(residuals, 30); grid on;
  xlabel(sprintf('Residuo = observado - previsto (%s)', unit)); ylabel('Frequencia');
  title(sprintf('Residuos (media %.2f, desvio %.2f)', mean(residuals), std(residuals)));
end
