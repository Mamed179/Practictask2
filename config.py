# ==================== ОБЩИЕ ПАРАМЕТРЫ ====================
RANDOM_SEED = 42
ENV_NAME = "FrozenLake-v1"  # или "FrozenLake8x8-v1"
MAP_SIZE = 4  # 4x4 или 8x8
IS_SLIPPERY = True

# ==================== ПАРАМЕТРЫ ОБУЧЕНИЯ ====================
TRAINING_CONFIG = {
    'alpha': 0.1,           # скорость обучения
    'gamma': 0.99,          # коэффициент дисконтирования
    'epsilon_start': 1.0,   # начальный epsilon
    'epsilon_min': 0.01,    # минимальный epsilon
    'epsilon_decay': 0.995, # коэффициент уменьшения epsilon
    'n_episodes': 8000,     # количество эпизодов
    'window_size': 100,     # размер скользящего окна для сглаживания
}

# ==================== ПАРАМЕТРЫ ВИЗУАЛИЗАЦИИ ====================
VISUALIZATION_CONFIG = {
    'save_figures': False,   # сохранять ли графики в PNG
    'figures_dir': 'figures', # директория для сохранения
    'show_plots': True,      # показывать ли графики интерактивно
    'animation_interval': 100, # интервал анимации в мс
}