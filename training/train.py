import sys
import os

# Добавляем корневую папку проекта в путь поиска модулей (чтобы можно было импортировать из core/)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import chess
from core.chess_game import ChessGame          # Класс, который управляет шахматной партией
from core.agent import DQNAgent                # Наш агент DQN
from typing import Tuple, Dict, List
import json
from datetime import datetime


class RewardShaper:
    """
    Класс для формирования наград (Reward Shaping).
    Помогает агенту лучше понимать, какие ходы хорошие, а какие — плохие.
    """
    def __init__(self, win_reward: float = 1.0, loss_penalty: float = -1.0,
                 move_penalty: float = -0.001, capture_bonus: float = 0.1,
                 check_bonus: float = 0.05, checkmate_bonus: float = 1.0):
        
        # Основные награды и штрафы
        self.win_reward = win_reward           # Награда за победу (+1.0)
        self.loss_penalty = loss_penalty       # Штраф за поражение (-1.0)
        self.move_penalty = move_penalty       # Небольшой штраф за каждый сделанный ход (-0.001)
        self.capture_bonus = capture_bonus     # Бонус за взятие фигуры
        self.check_bonus = check_bonus         # Бонус за шах
        self.checkmate_bonus = checkmate_bonus # Большой бонус за мат

    def get_move_reward(self, game: ChessGame, move: chess.Move, is_white: bool) -> float:
        """
        Рассчитывает награду за один конкретный ход.
        """
        reward = self.move_penalty             # Начинаем с небольшого штрафа за каждый ход
        
        # === Бонус за взятие фигуры ===
        if game.board.is_capture(move):        # Если этот ход — взятие
            captured_piece = game.board.piece_at(move.to_square)  # Какая фигура стоит на клетке
            if captured_piece:
                # Ценность фигур (стандартные шахматные значения)
                piece_values = {
                    chess.PAWN: 1,
                    chess.KNIGHT: 3,
                    chess.BISHOP: 3,
                    chess.ROOK: 5,
                    chess.QUEEN: 9,
                    chess.KING: 0
                }
                piece_value = piece_values.get(captured_piece.piece_type, 1)
                reward += self.capture_bonus * piece_value   # Добавляем бонус пропорционально ценности фигуры
        
        # === Проверяем последствия хода (шах или мат) ===
        game.board.push(move)                  # Временно делаем ход
        
        if game.is_checkmate():                # Если после хода — мат
            reward += self.checkmate_bonus
        elif game.is_check():                  # Если после хода — шах
            reward += self.check_bonus
        
        game.board.pop()                       # Отменяем ход (возвращаем доску в прежнее состояние)
        
        return reward

    def get_game_end_reward(self, result: float, is_white: bool) -> float:
        """
        Возвращает финальную награду за результат всей партии.
        result: 1.0 = победа белых, -1.0 = победа чёрных, 0.0 = ничья
        """
        if is_white:                           # Для белых
            if result == 1.0:
                return self.win_reward         # Белые выиграли
            elif result == -1.0:
                return self.loss_penalty       # Белые проиграли
        else:                                  # Для чёрных
            if result == -1.0:
                return self.win_reward         # Чёрные выиграли
            elif result == 1.0:
                return self.loss_penalty       # Чёрные проиграли
        
        return 0.0                             # Ничья — награда 0


class ChessTrainer:
    """
    Главный класс для тренировки двух агентов друг против друга.
    """
    def __init__(self, agent1: DQNAgent, agent2: DQNAgent,
                 reward_shaper: RewardShaper = None):
        
        self.agent1 = agent1                   # Агент за белых
        self.agent2 = agent2                   # Агент за чёрных
        self.reward_shaper = reward_shaper or RewardShaper()  # Если не передали — создаём стандартный
        
        # Статистика обучения
        self.episode_stats = {
            'total_games': 0,
            'agent1_wins': 0,
            'agent2_wins': 0,
            'draws': 0,
            'avg_game_length': 0,
            'game_lengths': [],                # Длины всех сыгранных партий
            'agent1_total_rewards': [],        # Суммарная награда агента 1 за каждую игру
            'agent2_total_rewards': [],
            'total_rewards': []                # Сумма наград обоих агентов
        }

    def play_game(self, training: bool = True) -> Tuple[float, int]:
        """
        Играет одну полную партию между двумя агентами.
        Возвращает: (result, move_count)
            result: 1.0 = победа белых, -1.0 = победа чёрных, 0.0 = ничья
        """
        game = ChessGame()                     # Создаём новую шахматную партию
        max_moves = 300                        # Максимальное количество ходов в партии
        move_count = 0
        
        agent1_experiences = []                # Список всех переходов белого агента
        agent2_experiences = []                # Список всех переходов чёрного агента
        
        while not game.is_game_over() and move_count < max_moves:
            
            # ====================== ХОД БЕЛЫХ (AGENT 1) ======================
            state = game.get_state()                       # Получаем текущее состояние доски (64,)
            legal_moves = game.get_legal_moves()           # Все разрешённые ходы
            
            if not legal_moves:                            # Если нет ходов (пат)
                break
            
            move = self.agent1.select_action(state, legal_moves, training=training)
            if move is None:
                break
            
            # Рассчитываем награду за этот ход
            move_reward = self.reward_shaper.get_move_reward(game, move, is_white=True)
            
            game.make_move(move)                           # Делаем ход
            move_count += 1
            next_state = game.get_state()                  # Новое состояние после хода
            is_done = game.is_game_over()                  # Закончилась ли партия?
            
            # Сохраняем опыт белого агента
            agent1_experiences.append((state, move, move_reward, next_state, is_done, legal_moves))
            
            if is_done:
                break
            
            # ====================== ХОД ЧЁРНЫХ (AGENT 2) ======================
            state = next_state
            legal_moves = game.get_legal_moves()
            
            if not legal_moves:
                break
            
            move = self.agent2.select_action(state, legal_moves, training=training)
            if move is None:
                break
            
            move_reward = self.reward_shaper.get_move_reward(game, move, is_white=False)
            
            game.make_move(move)
            move_count += 1
            next_state = game.get_state()
            is_done = game.is_game_over()
            
            agent2_experiences.append((state, move, move_reward, next_state, is_done, legal_moves))
        
        # Если партия превысила лимит ходов — считаем ничьей
        result = game.get_game_result()
        if move_count >= max_moves:
            result = 0.0

        # === Добавляем финальную награду за результат партии ===
        agent1_game_reward = 0.0
        agent2_game_reward = 0.0

        # Для белых
        for i, (state, move, move_reward, next_state, _, legal_moves) in enumerate(agent1_experiences):
            is_final = (i == len(agent1_experiences) - 1)          # Последний ход в партии?
            final_reward = move_reward
            if is_final:
                final_reward += self.reward_shaper.get_game_end_reward(result, is_white=True)
            
            agent1_game_reward += final_reward
            self.agent1.remember(state, move, final_reward, next_state, is_final, legal_moves)

        # Для чёрных
        for i, (state, move, move_reward, next_state, _, legal_moves) in enumerate(agent2_experiences):
            is_final = (i == len(agent2_experiences) - 1)
            final_reward = move_reward
            if is_final:
                final_reward += self.reward_shaper.get_game_end_reward(result, is_white=False)
            
            agent2_game_reward += final_reward
            self.agent2.remember(state, move, final_reward, next_state, is_final, legal_moves)

        # === Обновляем статистику ===
        self.episode_stats['total_games'] += 1
        self.episode_stats['game_lengths'].append(move_count)
        self.episode_stats['agent1_total_rewards'].append(agent1_game_reward)
        self.episode_stats['agent2_total_rewards'].append(agent2_game_reward)
        self.episode_stats['total_rewards'].append(agent1_game_reward + agent2_game_reward)
        
        # Средняя длина последних 100 игр
        self.episode_stats['avg_game_length'] = np.mean(self.episode_stats['game_lengths'][-100:])

        # Считаем победы
        if result == 1.0:
            self.episode_stats['agent1_wins'] += 1
        elif result == -1.0:
            self.episode_stats['agent2_wins'] += 1
        else:
            self.episode_stats['draws'] += 1
        
        return result, move_count

    def train_epoch(self, num_games: int = 100, batch_size: int = 60,
                   training_batches_per_game: int = 10) -> Dict:
        """
        Проводит одну эпоху обучения — играет num_games партий и обучает агентов.
        """
        epoch_results = {
            'total_games': 0,
            'agent1_wins': 0,
            'agent2_wins': 0,
            'draws': 0,
            'avg_game_length': 0,
            'epsilon': self.agent1.epsilon,
        }
        
        for game_num in range(num_games):
            # Сыграть одну игру
            result, game_length = self.play_game(training=True)
            epoch_results['total_games'] += 1
            
            # Обновляем счётчики побед в эпохе
            if result == 1.0:
                epoch_results['agent1_wins'] += 1
            elif result == -1.0:
                epoch_results['agent2_wins'] += 1
            else:
                epoch_results['draws'] += 1
            
            # === Обучение после каждой игры ===
            for _ in range(training_batches_per_game):          # Делаем несколько шагов обучения
                if len(self.agent1.replay_buffer) >= batch_size:
                    self.agent1.replay(batch_size=batch_size)
                
                if len(self.agent2.replay_buffer) >= batch_size:
                    self.agent2.replay(batch_size=batch_size)
            
            # Уменьшаем epsilon (агенты становятся менее случайными)
            self.agent1.decay_epsilon()
            self.agent2.decay_epsilon()
        
        # Записываем финальную статистику эпохи
        epoch_results['avg_game_length'] = self.episode_stats['avg_game_length']
        epoch_results['epsilon'] = self.agent1.epsilon
        
        return epoch_results

    def get_statistics(self) -> Dict:
        """Возвращает текущую статистику обучения"""
        total = self.episode_stats['total_games']
        if total > 0:
            return {
                'total_games': total,
                'agent1_win_rate': self.episode_stats['agent1_wins'] / total,
                'agent2_win_rate': self.episode_stats['agent2_wins'] / total,
                'draw_rate': self.episode_stats['draws'] / total,
                'avg_game_length': self.episode_stats['avg_game_length'],
                'agent1_wins': self.episode_stats['agent1_wins'],
                'agent2_wins': self.episode_stats['agent2_wins'],
                'draws': self.episode_stats['draws']
            }
        return self.episode_stats

    def save_checkpoint(self, checkpoint_dir: str, epoch: int):
        """Сохраняет модели агентов и статистику"""
        import os
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Сохраняем модели
        self.agent1.save_model(os.path.join(checkpoint_dir, f'agent1_epoch_{epoch}.h5'))
        self.agent2.save_model(os.path.join(checkpoint_dir, f'agent2_epoch_{epoch}.h5'))
        
        # Сохраняем статистику в json
        stats = self.get_statistics()
        stats['timestamp'] = datetime.now().isoformat()
        with open(os.path.join(checkpoint_dir, f'stats_epoch_{epoch}.json'), 'w') as f:
            json.dump(stats, f, indent=2)

    def plot_rewards(self, save_path: str = "reward_progress.png", smooth_window: int = 50):
        """Строит и сохраняет график прогресса наград"""
        import matplotlib.pyplot as plt
        
        rewards = self.episode_stats['total_rewards']
        if len(rewards) == 0:
            print("⚠️ Нет данных для построения графика")
            return
            
        x = np.arange(1, len(rewards) + 1)
        
        # Сглаживание графика
        if len(rewards) >= smooth_window:
            smoothed = np.convolve(rewards, np.ones(smooth_window)/smooth_window, mode='valid')
            smooth_x = np.arange(smooth_window, len(rewards) + 1)
        else:
            smoothed = rewards
            smooth_x = x
        
        plt.figure(figsize=(12, 6))
        
        plt.plot(x, rewards, alpha=0.3, color="#818cf8", label="Общая награда за игру", linewidth=1)
        plt.plot(smooth_x, smoothed, color="#4f46e5", label=f"Сглаженная (окно={smooth_window})", linewidth=2.5)
        
        plt.xlabel("Количество игр", fontsize=12)
        plt.ylabel("Общая награда", fontsize=12)
        plt.title("Прогресс обучения — Награда за игру", fontsize=14, pad=20)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.close()                       # Закрываем фигуру, чтобы не висело окно
        
        print(f"✅ График сохранён: {save_path}")