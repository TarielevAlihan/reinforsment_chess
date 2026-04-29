import numpy as np
import tensorflow as tf
import random
from typing import List, Optional
import chess
from .replay_buffer import ReplayBuffer


class DQNAgent:
    """
    Агент DQN (Deep Q-Network) для игры в шахматы.
    Использует нейронную сеть для оценки качества ходов (Q-values).
    """

    def __init__(self, state_size: int = 64, action_size: int = 4096,
                 learning_rate: float = 0.001, gamma: float = 0.99,
                 epsilon: float = 1.0, epsilon_decay: float = 0.995,
                 epsilon_min: float = 0.01, agent_name: str = "Agent"):
        
        # === Основные параметры агента ===
        self.state_size = state_size          # Размер входа нейросети (сейчас 64 — по одному на клетку доски)
        self.action_size = action_size        # Размер выхода = 64*64 = 4096 возможных ходов (откуда → куда)
        
        self.learning_rate = learning_rate    # Скорость обучения нейронной сети
        self.gamma = gamma                    # Коэффициент дисконтирования будущих наград (0.99 = будущее важно)
        
        self.epsilon = epsilon                # Вероятность случайного хода (exploration)
        self.epsilon_decay = epsilon_decay    # На сколько уменьшается epsilon после каждой партии
        self.epsilon_min = epsilon_min        # Минимальное значение epsilon (не ниже 1%)
        
        self.agent_name = agent_name          # Имя агента (для удобства при печати)

        # === Буфер памяти и параметры обучения ===
        self.replay_buffer = ReplayBuffer(max_size=10000)  # Хранит до 10 000 прошлых ходов
        self.batch_size = 32                  # Сколько примеров берём за один раз для обучения

        # === Нейронные сети ===
        self.model = self._build_model()              # Основная нейросеть (учится)
        self.target_model = self._build_model()       # Целевая сеть (для стабильности обучения)
        self.update_target_model()                    # Копируем веса из model в target_model

        # === Счётчики ===
        self.training_count = 0               # Сколько раз уже обучали сеть
        self.episode_count = 0                # Сколько партий сыграно
        self.update_target_freq = 500         # Как часто обновлять target_model (каждые 500 обучений)

    def _build_model(self) -> tf.keras.Model:
        """Создаёт нейронную сеть"""
        model = tf.keras.Sequential([
            # Первый скрытый слой: 128 нейронов
            tf.keras.layers.Dense(128, activation='relu', input_shape=(self.state_size,)),
            tf.keras.layers.BatchNormalization(),   # Стабилизирует обучение
            tf.keras.layers.Dropout(0.2),            # Выключает 20% нейронов (против переобучения)
            
            # Второй скрытый слой: 64 нейрона
            tf.keras.layers.Dense(64, activation='relu'),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),
            
            # Выходной слой: по одному значению Q на каждый возможный ход
            tf.keras.layers.Dense(self.action_size, activation='linear')
        ])
        
        # Компиляция модели
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.learning_rate),  # Оптимизатор
            loss='mse'  # Mean Squared Error — среднеквадратичная ошибка
        )
        return model

    def update_target_model(self):
        """Копирует веса из основной сети в целевую сеть"""
        self.target_model.set_weights(self.model.get_weights())

    def select_action(self, state: np.ndarray, legal_moves: List[chess.Move], 
                     training: bool = True) -> Optional[chess.Move]:
        """
        Выбирает ход.
        Во время обучения с вероятностью epsilon делает случайный ход (исследование).
        В остальное время выбирает лучший ход по мнению нейросети.
        """
        
        # === Исследование (Exploration) ===
        if training and random.random() < self.epsilon:
            return random.choice(legal_moves)   # Случайный легальный ход
        
        # Если нет легальных ходов — возвращаем None
        if len(legal_moves) == 0:
            return None
        
        # === Эксплуатация (Exploitation) ===
        # Превращаем состояние в формат, понятный нейросети
        state_tensor = np.expand_dims(state, axis=0)          # Добавляем размерность батча
        
        # Получаем Q-values для всех 4096 возможных действий
        q_values = self.model.predict(state_tensor, verbose=0)[0]
        
        # Ищем среди легальных ходов тот, у которого самое высокое Q-value
        best_move = None
        best_q_value = -float('inf')          # Начальное очень маленькое значение
        
        for move in legal_moves:
            # Преобразуем шахматный ход в индекс от 0 до 4095
            action_idx = move.from_square * 64 + move.to_square
            
            q_value = q_values[action_idx]    # Берём Q-value для этого хода
            
            # Если этот ход лучше предыдущего лучшего — запоминаем его
            if q_value > best_q_value:
                best_q_value = q_value
                best_move = move
        
        # Возвращаем лучший ход, или случайный, если ничего не нашли
        return best_move if best_move else random.choice(legal_moves)

    def remember(self, state: np.ndarray, action: chess.Move, reward: float,
                next_state: np.ndarray, done: bool, legal_moves: List[chess.Move] = None):
        """
        Сохраняет один переход (опыт) в буфер памяти.
        """
        if action is None:
            return
        
        # Преобразуем ход в числовой индекс
        action_idx = action.from_square * 64 + action.to_square
        
        # Добавляем опыт в replay buffer
        self.replay_buffer.add(state, action_idx, reward, next_state, done)

    def replay(self, batch_size: Optional[int] = None):
        """
        Основная функция обучения агента (DQN update).
        Берёт батч из буфера и обучает нейросеть.
        """
        if batch_size is None:
            batch_size = self.batch_size
        
        # Если в буфере мало данных — ничего не делаем
        if len(self.replay_buffer) < batch_size:
            return
        
        # Достаём случайный батч из памяти
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        # Получаем текущие предсказания Q-values от основной сети
        targets = self.model.predict(states, verbose=0)
        
        # Получаем Q-values следующего состояния от целевой сети (для стабильности)
        next_q_values = self.target_model.predict(next_states, verbose=0)
        
        # Обновляем цели (targets) для каждого примера в батче
        for i in range(batch_size):
            if dones[i]:                          # Если партия закончилась
                targets[i][actions[i]] = rewards[i]          # Цель = просто полученная награда
            else:
                # Цель = награда + gamma * максимальное Q-value следующего состояния
                targets[i][actions[i]] = rewards[i] + self.gamma * np.max(next_q_values[i])
        
        # Обучаем основную сеть на новых целях
        self.model.train_on_batch(states, targets)
        self.training_count += 1                  # Увеличиваем счётчик обучений
        
        # Периодически обновляем целевую сеть
        if self.training_count % self.update_target_freq == 0:
            self.update_target_model()

    def decay_epsilon(self):
        """Уменьшает вероятность случайных ходов (epsilon)"""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def save_model(self, filepath: str):
        """Сохраняет обученную модель на диск"""
        self.model.save(filepath)

    def load_model(self, filepath: str):
        """Загружает модель с диска"""
        self.model = tf.keras.models.load_model(filepath)
        self.update_target_model()          # После загрузки обновляем target_model

    def reset_epsilon(self, epsilon: float = None):
        """Сбрасывает epsilon (обычно в начало новой тренировки)"""
        self.epsilon = epsilon if epsilon is not None else 1.0

    def __repr__(self):
        """Красивое отображение агента при print()"""
        return f"{self.agent_name}(ε={self.epsilon:.3f}, trains={self.training_count})"