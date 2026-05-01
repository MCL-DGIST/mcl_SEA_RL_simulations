function plot_sim2real_gap(results, controllers)
% PLOT_SIM2REAL_GAP  Compare nominal vs perturbed-plant evaluation rewards

    n_ctrl = length(controllers);
    nominal   = zeros(n_ctrl, 1);
    perturbed = zeros(n_ctrl, 1);
    
    for c = 1:n_ctrl
        nominal(c)   = results.(controllers{c}).metrics.total_reward;
        perturbed(c) = results.(controllers{c}).metrics_perturbed.total_reward;
    end
    
    ctrl_labels = cellfun(@(s) strrep(s, '_', ' '), controllers, ...
                          'UniformOutput', false);
    
    figure('Position', [100 100 600 400]);
    bar([nominal, perturbed]);
    set(gca, 'XTickLabel', ctrl_labels);
    ylabel('Total Reward');
    legend({'Nominal plant', 'Perturbed (+20% J_l)'}, 'Location', 'southeast');
    title('Sim-to-Real Gap Proxy');
    grid on;
    
    saveas(gcf, 'fig_sim2real.png');
end
