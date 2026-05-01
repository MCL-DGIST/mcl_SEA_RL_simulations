function plot_learning_curves_multiseed(results, controllers)
% PLOT_LEARNING_CURVES_MULTISEED  Mean + std band learning curves.

    figure('Position', [100 100 800 450]);
    hold on;
    colors = {[0.80 0.20 0.20], [0.20 0.50 0.80], [0.20 0.70 0.40]};
    
    handles = gobjects(length(controllers), 1);
    
    for c = 1:length(controllers)
        name = controllers{c};
        mu    = results.(name).avg_reward_mean;
        sigma = results.(name).avg_reward_std;
        x     = (1:length(mu))';
        
        % Shaded ±1 std region
        upper = mu + sigma;
        lower = mu - sigma;
        fill([x; flipud(x)], [upper; flipud(lower)], colors{c}, ...
             'FaceAlpha', 0.18, 'EdgeColor', 'none', ...
             'HandleVisibility', 'off');
        
        % Mean line
        handles(c) = plot(x, mu, 'LineWidth', 2.2, 'Color', colors{c}, ...
                          'DisplayName', strrep(name, '_', ' '));
    end
    
    xlabel('Episode', 'FontSize', 12);
    ylabel('Average Reward', 'FontSize', 12);
    title('Learning Curves (mean \pm std across seeds)', 'FontSize', 13);
    legend(handles, 'Location', 'southeast', 'FontSize', 11);
    grid on;
    set(gca, 'FontSize', 11);
    
    saveas(gcf, 'fig_learning_curves_multiseed.png');
end
