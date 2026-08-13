clc; clear; close all;
warning('off', 'stats:kmeans:FailedToConverge');
targets = [
    99.52, 176.79;    69.98, 128.11;    14.26,  47.23;    29.76,  28.61;    43.86,  28.69;
    58.26,  28.65;    72.24,  28.88;    72.72,  47.25;   101.55,  35.19;   128.52,  34.75;
   182.00,  35.60;   212.02,  66.48;   241.00,  35.49;   253.52,  65.92;   328.22,  35.65;
   382.32,  65.46;   414.82,  35.29;   488.24,  38.66;   488.25,  74.97;   488.21, 111.23;
   488.19, 147.42;   475.89, 210.00;   504.15, 209.74;   504.41, 242.50;   475.95, 242.33;
   434.69, 269.67;   435.42, 243.25;   389.04, 190.68;   347.04, 190.80;   320.65, 145.34;
   306.21, 144.99;   291.88, 145.15;   197.51, 118.02;   197.56, 203.37;   229.78, 236.36;
   253.46, 200.98;   297.44, 243.58;   346.87, 302.47;   388.83, 322.79;   435.02, 331.81;
   487.28, 333.88;   487.51, 370.13;   434.48, 358.13;   409.30, 407.36;   358.10, 406.88;
   297.38, 333.97;   223.16, 292.57;   191.16, 313.69;   191.36, 357.39;   191.37, 400.71;
   113.07, 339.71;    56.59, 339.49;   149.50, 244.00
];

scale_factor = 0.07251; 

D = size(targets, 1);
dist_matrix = zeros(D, D);
for i = 1:D
    for j = 1:D
        dist_matrix(i,j) = norm(targets(i,:) - targets(j,:));
    end
end

pop_size = 80;         
max_iter = 1000;        
m_clusters = 4;         
p_replace = 0.15;        
p_one_center = 0.4;     
p_two_centers = 0.5;    
k_slope = 80; 
Q1_max = 0.8;
Q1_min = 0.05;

num_runs = 10;                     
run_times = zeros(num_runs, 1);    
run_bests = zeros(num_runs, 1);    

fprintf('Improved BSO 路径规划 (%d 次独立运行)...\n', num_runs);
fprintf('--------------------------------------------------\n');

total_tic = tic; 
for run_idx = 1:num_runs
    run_tic = tic; 
    
    X = zeros(pop_size, D);
    X(1, :) = rand(1, D);
    for i = 2:pop_size
        X(i, :) = abs(sin(pi * X(i-1, :))); 
    end
    fitness = zeros(pop_size, 1);
    routes = zeros(pop_size, D);
    q_chaos = rand(); 
    
    for i = 1:pop_size
        [~, raw_route] = sort(X(i,:)); 
        raw_route = circshift(raw_route, [0, randi(D)]); 
        [optimized_route, fit_val] = apply_single_pass_2opt(raw_route, dist_matrix); 
        
        optimized_route = canonicalize_route(optimized_route);
        chaos_vals = sort(abs(sin(pi * rand(1, D)))) * 0.1;
        temp_X = zeros(1, D);
        temp_X(optimized_route) = chaos_vals; 
        X(i, :) = temp_X; 
        
        routes(i,:) = optimized_route;
        fitness(i) = fit_val;
    end
    
    [global_best_fit, best_idx] = min(fitness);
    global_best_X = X(best_idx, :);
    global_best_route = routes(best_idx, :);
    convergence_curve = zeros(max_iter, 1);
    
    for iter = 1:max_iter
        [idx, ~] = kmeans(X, m_clusters, 'MaxIter', 30, 'EmptyAction', 'singleton', 'Display', 'off');
        
        centers = zeros(m_clusters, D);
        for j = 1:m_clusters
            cluster_members = find(idx == j);
            if ~isempty(cluster_members)
                [~, best_member_idx] = min(fitness(cluster_members));
                centers(j, :) = X(cluster_members(best_member_idx), :);
            else
                centers(j, :) = abs(sin(pi * rand(1, D))); 
            end
        end
        
        if rand < p_replace
            rand_cluster = randi([1, m_clusters]);
            centers(rand_cluster, :) = mod(global_best_X + 0.08 * abs(sin(pi * rand(1, D))), 1);
        end
        
        Q1_Ic = Q1_min + (Q1_max - Q1_min) * exp(1 - max_iter / (max_iter - iter + 1));
        
        X_new = zeros(pop_size, D);
        for i = 1:pop_size
            q_chaos = abs(sin(pi * q_chaos));
            Q11 = q_chaos; 
            
            if Q11 >= Q1_Ic
                c1 = randi([1, m_clusters]);
                if rand < p_one_center
                    selected_X = centers(c1, :);
                else
                    members = find(idx == c1);
                    if ~isempty(members), selected_X = X(members(randi([1, length(members)])), :); else, selected_X = centers(c1, :); end
                end
            else
                c1 = randi([1, m_clusters]);
                c2 = randi([1, m_clusters]);
                while c1 == c2 && m_clusters > 1, c2 = randi([1, m_clusters]); end
                if rand < p_two_centers
                    selected_X = 0.5 * (centers(c1, :) + centers(c2, :));
                else
                    members1 = find(idx == c1); members2 = find(idx == c2);
                    if ~isempty(members1) && ~isempty(members2)
                        selected_X = 0.5 * (X(members1(randi([1, length(members1)])), :) + X(members2(randi([1, length(members2)])), :));
                    else
                        selected_X = 0.5 * (centers(c1, :) + centers(c2, :));
                    end
                end
            end
            
            xi = max(1e-4, 0.05 * logsig(((0.5 * max_iter - iter) / k_slope))) * rand(); 
            X_new(i, :) = selected_X + xi * randn(1, D);
            X_new(i, :) = mod(X_new(i, :), 1); 
        end
        
        p_local_trigger = 1.0 - Q1_Ic; 
        
        for i = 1:pop_size
            [~, raw_new_route] = sort(X_new(i,:));
            raw_new_route = circshift(raw_new_route, [0, randi(D)]); 
            
            if rand < p_local_trigger
                [new_route, new_fitness] = apply_single_pass_2opt(raw_new_route, dist_matrix);
            else
                new_route = raw_new_route;
                new_fitness = calcRouteLength(new_route, dist_matrix);
            end
            
            if new_fitness < fitness(i)
                new_route = canonicalize_route(new_route);
                chaos_vals = sort(abs(sin(pi * rand(1, D)))) * 0.1;
                temp_X = zeros(1, D);
                temp_X(new_route) = chaos_vals; 
                X(i, :) = temp_X; 
                
                routes(i, :) = new_route;
                fitness(i) = new_fitness;
            end
            
            if fitness(i) < global_best_fit
                global_best_fit = fitness(i);
                global_best_X = X(i, :);
                global_best_route = routes(i, :);
            end
        end
        
        convergence_curve(iter) = global_best_fit * scale_factor;
    end
    
    run_times(run_idx) = toc(run_tic); 
    run_bests(run_idx) = global_best_fit * scale_factor; 
    fprintf('Run %2d Finished | Time: %5.2f s | Best Distance: %.2f mm\n', run_idx, run_times(run_idx), run_bests(run_idx));
end

total_time = toc(total_tic); 
fprintf('--------------------------------------------------\n');
fprintf('Board 1 (53个点) 10次独立运行统计结果 (单位: mm):\n');
fprintf('总耗时:        %.2f 秒\n', total_time);
fprintf('平均耗时:      %.2f 秒/次\n', mean(run_times));
fprintf('最优距离(Best): %.2f mm\n', min(run_bests));
fprintf('最差距离(Worst):%.2f mm\n', max(run_bests));
fprintf('平均距离(Mean): %.2f mm\n', mean(run_bests));
fprintf('标准差(Std):    %.2f\n', std(run_bests));

figure(1);
plot(1:max_iter, convergence_curve, 'LineWidth', 2.0, 'Color', '#0072BD');
title('Improved BSO Convergence Curve - Board 1');
xlabel('Number of iterations');
ylabel('Path distance (mm)');
grid on;

figure(2);
plot(targets(global_best_route, 1) * scale_factor, targets(global_best_route, 2) * scale_factor, '-o', 'MarkerSize', 5, ...
    'MarkerFaceColor', 'w', 'LineWidth', 1.2, 'Color', 'k');
hold on;
plot(targets(global_best_route(1), 1) * scale_factor, targets(global_best_route(1), 2) * scale_factor, 'ro', 'MarkerSize', 7, 'MarkerFaceColor', 'r');
title(sprintf('Improved BSO Best Path - Board 1 (Length: %.2f mm)', min(run_bests)));
xlabel('x (mm)');
ylabel('y (mm)');
text(targets(global_best_route(1), 1) * scale_factor + 1, targets(global_best_route(1), 2) * scale_factor - 1, 'initial point');
grid on;

function total_dist = calcRouteLength(route, dist_matrix)
    n = length(route);
    total_dist = 0;
    for k = 1:(n-1)
        total_dist = total_dist + dist_matrix(route(k), route(k+1));
    end
    total_dist = total_dist + dist_matrix(route(n), route(1));
end

function canon_route = canonicalize_route(r)
    idx = find(r == 1, 1);
    r = circshift(r, -(idx-1));
    if r(2) > r(end)
        r(2:end) = flip(r(2:end));
    end
    canon_route = r;
end

function [best_route, best_dist] = apply_single_pass_2opt(route, dist_matrix)
    best_route = route;
    best_dist = calcRouteLength(best_route, dist_matrix);
    
    for i = 1:length(best_route)-2
        for j = i+2:length(best_route)
            if i==1 && j==length(best_route)
                continue; 
            end
            n1 = best_route(i);
            n2 = best_route(i+1);
            n3 = best_route(j);
            if j == length(best_route)
                n4 = best_route(1);
            else
                n4 = best_route(j+1);
            end
            d_old = dist_matrix(n1, n2) + dist_matrix(n3, n4);
            d_new = dist_matrix(n1, n3) + dist_matrix(n2, n4);
            if d_new < d_old - 1e-4
                best_route(i+1:j) = best_route(j:-1:i+1);
                best_dist = best_dist - d_old + d_new;
            end
        end
    end
end