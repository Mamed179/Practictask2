import numpy as np
import warnings

warnings.filterwarnings('ignore')

from config import TRAINING_CONFIG, RANDOM_SEED, VISUALIZATION_CONFIG
from environment import FrozenLakeEnv
from q_learning import QLearning
from sarsa import SARSA
from visualization import RLVisualization


def main():
    """
    Основная функция запуска.
    """
    # Фиксируем seed для воспроизводимости
    np.random.seed(RANDOM_SEED)

    print("=" * 60)
    print("FROZENLAKE: Q-Learning vs SARSA")
    print("=" * 60)

    # Создаём среду
    env = FrozenLakeEnv(map_size=4, is_slippery=True)

    # ==================== Обучение Q-Learning ====================
    print("\n[1/4] Обучение Q-Learning...")
    q_learning = QLearning(env, TRAINING_CONFIG)
    q_learning.train()
    q_success, q_reward = q_learning.evaluate(n_episodes=1000)

    # ==================== Обучение SARSA ====================
    print("\n[2/4] Обучение SARSA...")
    sarsa = SARSA(env, TRAINING_CONFIG)
    sarsa.train()
    s_success, s_reward = sarsa.evaluate(n_episodes=1000)

    # ==================== Сравнение ====================
    print("\n[3/4] Результаты:")
    print(f"  Q-Learning: успешность {q_success * 100:.1f}%, средняя награда {q_reward:.3f}")
    print(f"  SARSA:      успешность {s_success * 100:.1f}%, средняя награда {s_reward:.3f}")


    # ==================== Визуализация ====================
    print("\n[4/4] Визуализация...")

    save_path = VISUALIZATION_CONFIG['figures_dir'] if VISUALIZATION_CONFIG['save_figures'] else None

    viz = RLVisualization(q_learning, sarsa, env)
    viz.plot_all(save_path)

    print("\nГотово!")

    # Закрываем среду
    env.close()


if __name__ == "__main__":
    main()