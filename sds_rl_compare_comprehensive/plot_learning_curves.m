function plot_learning_curves(results, controllers)
% PLOT_LEARNING_CURVES  Episode-averaged reward over training

    figure('Position', [100 100 700 400]);
    hold on;
    colors = {[0.8 0.2 0.2], [0.2 0.6 0.8], [0.2 0.8 0.4]};
    
    for c = 1:length(controllers)
        name = controllers{c};
        r = results.(name).training.AverageReward;
        plot(r, 'LineWidth', 2, 'Color', colors{c}, ...
             'DisplayName', strrep(name, '_', ' '));
    end
    
    xlabel('Episode');
    ylabel('Average Reward');
    title('Learning Curves: Three Low-Level Controllers');
    legend('Location', 'southeast');
    grid on;
    set(gca, 'FontSize', 11);
    
    saveas(gcf, 'fig_learning_curves.png');
end
