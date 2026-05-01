function plot_per_type_metrics(results, controllers)
% PLOT_PER_TYPE_METRICS  Grouped bar chart of NTE and reward per ref type.

    ref_types = {'sine', 'step', 'trapezoid'};
    n_types = length(ref_types);
    n_ctrl = length(controllers);
    
    NTE_mat    = zeros(n_types, n_ctrl);
    reward_mat = zeros(n_types, n_ctrl);
    
    for c = 1:n_ctrl
        name = controllers{c};
        pt = results.(name).metrics_per_type;
        for tt = 1:n_types
            NTE_mat(tt, c)    = pt.(ref_types{tt}).NTE_mean;
            reward_mat(tt, c) = pt.(ref_types{tt}).reward_mean;
        end
    end
    
    figure('Position', [100 100 1000 400]);
    
    subplot(1, 2, 1);
    bar(NTE_mat);
    set(gca, 'XTickLabel', ref_types);
    ylabel('NTE');
    title('Normalized Tracking Error');
    legend(cellfun(@(s) strrep(s, '_', ' '), controllers, 'UniformOutput', false), ...
           'Location', 'best');
    grid on;
    
    subplot(1, 2, 2);
    bar(reward_mat);
    set(gca, 'XTickLabel', ref_types);
    ylabel('Total Reward');
    title('Reward per Reference Type');
    legend(cellfun(@(s) strrep(s, '_', ' '), controllers, 'UniformOutput', false), ...
           'Location', 'best');
    grid on;
    
    sgtitle('Per-Reference-Type Performance Comparison', 'FontSize', 13);
    saveas(gcf, 'fig_per_type_metrics.png');
end
