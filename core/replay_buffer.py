import numpy as np
from collections import deque      # Специальная очередь с ограниченным размером
from typing import Tuple
import random


class ReplayBuffer:
    """
    Буфер воспроизведения опыта (Replay Buffer) — очень важная часть в DQN.
    Хранит прошлые переходы (state, action, reward, next_state, done),
    чтобы агент мог учиться на них позже, а не только сразу после хода.
    """

    def __init__(self, max_size: int = 20000):
        """
        Инициализация буфера.
        
        max_size — максимальное количество переходов, которые мы можем хранить.
        Когда буфер заполнится, старые переходы будут автоматически удаляться.
        """
        self.max_size = max_size                    # Максимальный размер буфера (по умолчанию 20 000)
        
        # deque с maxlen автоматически удаляет старые элементы, когда добавляем новые
        # Это очень эффективно по памяти и скорости
        self.buffer = deque(maxlen=max_size)

    def add(self, state: np.ndarray, action: int, reward: float, 
            next_state: np.ndarray, done: bool):
        """
        Добавляет один переход (опыт) в буфер.
        
        Параметры:
            state      — текущее состояние доски (вектор из 64 чисел)
            action     — индекс выполненного действия (число от 0 до 4095)
            reward     — награда, полученная за этот ход
            next_state — состояние доски после выполнения хода
            done       — True, если партия закончилась после этого хода
        """
        # Добавляем кортеж из 5 элементов в очередь
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Случайным образом достаёт batch_size переходов из буфера.
        
        Возвращает 5 отдельных массивов numpy:
            states, actions, rewards, next_states, dones
        """
        # Если в буфере меньше примеров, чем запрошено — берём всё, что есть
        if len(self.buffer) < batch_size:
            batch_size = len(self.buffer)
        
        # random.sample — выбирает batch_size уникальных элементов случайным образом
        # (без повторений в одном батче)
        batch = random.sample(self.buffer, batch_size)
        
        # Распаковываем батч в отдельные массивы
        # Каждый x — это кортеж (state, action, reward, next_state, done)
        
        states = np.array([x[0] for x in batch])      # Все состояния → массив формы (batch_size, 64)
        actions = np.array([x[1] for x in batch])     # Все действия → массив формы (batch_size,)
        rewards = np.array([x[2] for x in batch])     # Все награды → (batch_size,)
        next_states = np.array([x[3] for x in batch]) # Все следующие состояния → (batch_size, 64)
        dones = np.array([x[4] for x in batch])       # Все флаги завершения → (batch_size,) тип bool
        
        return states, actions, rewards, next_states, dones

    def __len__(self):
        """
        Позволяет использовать функцию len() для буфера:
        Пример: if len(replay_buffer) < 1000: ...
        """
        return len(self.buffer)

    def clear(self):
        """
        Полностью очищает буфер.
        Полезно, если хочешь начать обучение "с нуля" без старого опыта.
        """
        self.buffer.clear()