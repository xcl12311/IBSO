clc; clear; close all;
warning('off', 'stats:kmeans:FailedToConverge');

targets = [
    106.86, 321.30; 108.69, 372.14; 116.80, 583.48; 118.51, 631.38; 
    146.00, 688.62; 146.07, 757.51; 154.29,  50.47; 154.81,  94.94;
    174.22, 630.97; 175.34, 485.38; 194.58, 722.33; 212.56, 321.36;
    213.18, 368.34; 232.89, 485.18; 232.92, 631.34; 272.23, 698.12;
    271.97, 746.36; 310.12, 485.20; 310.76, 630.52; 328.82, 320.69;
    329.11, 369.16; 330.46, 697.95; 329.95, 746.90; 377.73, 485.00;
    378.35, 630.25; 388.14, 154.54; 387.90, 697.81; 388.13, 746.71;
    435.12, 320.69; 434.88, 368.95; 464.04, 455.55; 483.06, 107.47;
    483.73, 202.67; 484.49, 514.00; 484.55, 562.01; 484.81, 610.32;
    484.82, 755.79; 508.88, 271.59; 541.75, 658.58; 541.59, 513.80;
    551.58, 271.35; 556.33, 455.65; 589.71, 145.39; 590.04, 194.24;
    589.89, 251.68; 599.89, 368.45; 633.78, 416.95; 639.09, 803.78;
    639.42, 710.79; 667.28, 368.37; 686.73, 513.12; 687.31, 658.20;
    734.52, 145.24; 734.94, 193.65; 735.16, 513.16; 735.56, 658.27;
    736.38, 251.77; 744.48, 310.22; 744.43, 454.93; 783.83, 512.93;
    783.76, 706.29; 783.52, 754.56; 784.14, 658.09; 821.96, 309.88;
    821.93, 454.81; 831.43, 512.85; 831.47, 657.95; 879.79, 299.93;
    879.93, 445.15; 907.05, 183.44; 908.25, 647.78; 951.09, 647.53;
    958.16, 183.80
];
D = size(targets, 1);
dist_matrix = zeros(D, D);
for i = 1:D
    for j = 1:D
        dist_matrix(i,j) = norm(targets(i,:) - targets(j,:));
    end
end

pop_size = 100;         
max_iter = 2000;        
m_clusters = 5;         
p_replace = 0.2;        
p_one_center = 0.4;     
p_two_centers = 0.5;    
k_slope = 100; 
Q1_max = 0.8;
Q1_min = 0.02;

num_runs = 10;                     
run_times = zeros(num_runs, 1);    
run_bests = zeros(num_runs, 1);    
fprintf('Improved BSO %d 次独立运行...\n', num_runs);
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
        [idx, ~] = kmeans(X, m_clusters, 'MaxIter', 50, 'EmptyAction', 'singleton', 'Display', 'off');
        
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
            centers(rand_cluster, :) = mod(global_best_X + 0.05 * abs(sin(pi * rand(1, D))), 1);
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
            
            xi = max(1e-4, 0.02 * logsig(((0.5 * max_iter - iter) / k_slope))) * rand(); 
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
        
        convergence_curve(iter) = global_best_fit;
    end
    
    run_times(run_idx) = toc(run_tic); 
    run_bests(run_idx) = global_best_fit;
    fprintf('Run %2d Finished | Time: %6.2f s | Best Distance: %.2f\n', run_idx, run_times(run_idx), global_best_fit);
end
total_time = toc(total_tic); 

fprintf('--------------------------------------------------\n');
fprintf('Improved BSO 深度联合修复版 10 次运行统计结果:\n');
fprintf('总耗时:        %.2f 秒\n', total_time);
fprintf('平均耗时:      %.2f 秒/次\n', mean(run_times));
fprintf('最优距离(Best): %.2f\n', min(run_bests));
fprintf('最差距离(Worst):%.2f\n', max(run_bests));
fprintf('平均距离(Mean): %.2f\n', mean(run_bests));
fprintf('标准差(Std):    %.2f\n', std(run_bests));

figure(1);
plot(1:max_iter, convergence_curve, 'LineWidth', 2.5, 'Color', '#0072BD');
title('Improved BSO Convergence Curve (Board 2)');
xlabel('Number of iterations');
ylabel('Path distance (pixels)');
grid on;
figure(2);
plot(targets(global_best_route, 1), targets(global_best_route, 2), '-o', 'MarkerSize', 6, ...
    'MarkerFaceColor', 'w', 'LineWidth', 1.5, 'Color', 'k');
hold on;
plot(targets(global_best_route(1), 1), targets(global_best_route(1), 2), 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
title(sprintf('Improved BSO Best Path (Length: %.2f)', global_best_fit));
xlabel('x (pixels)');
ylabel('y (pixels)');
text(targets(global_best_route(1), 1) + 15, targets(global_best_route(1), 2) - 15, 'initial point');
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
