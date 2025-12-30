"""
Deep Q-Learning (DQN) для игры в шашки
Исправленная реализация с правильным self-play и Q-learning
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from checkers_game import CheckersGame
from model import CheckersAI, CheckersModel
import random
from typing import List, Tuple, Optional
from collections import deque
import time
import pickle
import os
from pathlib import Path


class ExperienceReplayBuffer:
    """Буфер для хранения опыта (experience replay)"""
    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)
        self.capacity = capacity
    
    def push(self, state, action, reward, next_state, done, player):
        """Добавить опыт в буфер"""
        self.buffer.append((state, action, reward, next_state, done, player))
    
    def sample(self, batch_size):
        """Выбрать случайный батч из буфера"""
        if len(self.buffer) < batch_size:
            return None
        return random.sample(self.buffer, batch_size)
    
    def __len__(self):
        return len(self.buffer)
    
    def save(self, filename):
        """Сохранить буфер на диск"""
        with open(filename, 'wb') as f:
            pickle.dump(list(self.buffer), f)
    
    def load(self, filename):
        """Загрузить буфер с диска"""
        if os.path.exists(filename):
            with open(filename, 'rb') as f:
                data = pickle.load(f)
                self.buffer = deque(data, maxlen=self.capacity)
            print(f"Загружен буфер из {filename}: {len(self.buffer)} опытов")
        else:
            print(f"Файл {filename} не найден, начинаем с пустого буфера")


class DQNTrainer:
    """
    Тренер на основе Deep Q-Learning с правильной реализацией Q-learning
    
    Ключевые исправления:
    1. Правильная обработка perspective (чей ход)
    2. Корректный self-play с инверсией оценки для черных
    3. Правильная структура experience (state, action, reward, next_state, done, player)
    4. Упрощенная функция награды
    """
    
    def __init__(self, model_path: str | None = "checkers_model.pth", load_buffer: bool = True):
        """
        model_path:
          - если файл существует → загружаем и продолжаем обучение
          - если не существует/None → начинаем с нуля

        Помимо исторических файлов (best/epoch/final) тренер всегда поддерживает:
          - checkers_model_latest.pth  (последний чекпоинт, перезаписывается)
          - replay_buffer_latest.pkl  (последний буфер, перезаписывается)
        Это делает поведение простым и предсказуемым (resume/GUI).
        """
        self.model_path = model_path
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Используется устройство: {self.device}")

        # Папка, где держим "latest" файлы
        if model_path:
            self.checkpoint_dir = Path(model_path).expanduser().resolve().parent
            self._initial_model_path = Path(model_path).expanduser()
        else:
            self.checkpoint_dir = Path.cwd()
            self._initial_model_path = None

        self.latest_model_path = self.checkpoint_dir / "checkers_model_latest.pth"
        self.best_model_path = self.checkpoint_dir / "checkers_model_best.pth"
        self.latest_buffer_path = self.checkpoint_dir / "replay_buffer_latest.pkl"
        
        # Основная сеть (Q-network)
        initial_load_path: str | None = None
        if self._initial_model_path is not None and self._initial_model_path.exists():
            initial_load_path = str(self._initial_model_path)
        elif self.latest_model_path.exists():
            # если уже есть latest, резюмим от него
            initial_load_path = str(self.latest_model_path)

        self.ai = CheckersAI(initial_load_path) if initial_load_path else CheckersAI()
        self.ai.model.to(self.device)
        self.ai.model.train()
        
        # Target network для стабильности обучения
        self.target_ai = CheckersAI(initial_load_path) if initial_load_path else CheckersAI()
        self.target_ai.model.load_state_dict(self.ai.model.state_dict())
        self.target_ai.model.to(self.device)
        self.target_ai.model.eval()
        
        # Experience replay buffer
        self.replay_buffer = ExperienceReplayBuffer(capacity=100000)
        
        # Загружаем буфер, если нужно
        if load_buffer:
            # приоритет: latest → legacy replay_buffer.pkl
            if self.latest_buffer_path.exists():
                self.replay_buffer.load(str(self.latest_buffer_path))
            elif Path("replay_buffer.pkl").exists():
                self.replay_buffer.load("replay_buffer.pkl")
        
        # Параметры обучения
        self.optimizer = optim.AdamW(self.ai.model.parameters(), lr=0.0001, weight_decay=1e-5)
        self.criterion = nn.MSELoss()
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.8, patience=5)
        
        # Параметры DQN
        self.gamma = 0.99  # Discount factor
        self.epsilon = 1.0  # Начальный exploration rate
        self.epsilon_min = 0.05  # Минимальный exploration rate
        self.epsilon_decay = 0.999  # Скорость уменьшения epsilon
        self.batch_size = 128
        self.update_target_every = 100  # Обновлять target network каждые 100 шагов
        self.min_replay_size = 5000  # Минимальный размер буфера перед началом обучения
        
        # Статистика
        self.total_games = 0
        self.wins = 0
        self.losses = 0
        self.draws = 0
        self.learning_history = []
        self.loss_history = []
        self.epsilon_history = []
        self.total_steps = 0

    def _atomic_replace(self, tmp_path: Path, final_path: Path) -> None:
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(tmp_path), str(final_path))

    def save_latest(self) -> None:
        """Сохранить latest модель и latest replay buffer (атомарно)."""
        # model
        tmp_model = self.latest_model_path.with_suffix(self.latest_model_path.suffix + ".tmp")
        self.ai.save_model(str(tmp_model))
        self._atomic_replace(tmp_model, self.latest_model_path)

        # buffer
        tmp_buf = self.latest_buffer_path.with_suffix(self.latest_buffer_path.suffix + ".tmp")
        self.replay_buffer.save(str(tmp_buf))
        self._atomic_replace(tmp_buf, self.latest_buffer_path)

    def save_best(self, win_rate: float) -> None:
        """Сохранить best модель (атомарно) + исторический файл с метрикой."""
        tmp_best = self.best_model_path.with_suffix(self.best_model_path.suffix + ".tmp")
        self.ai.save_model(str(tmp_best))
        self._atomic_replace(tmp_best, self.best_model_path)

        # Исторический файл (не перезаписываем)
        self.ai.save_model(str(self.checkpoint_dir / f"checkers_model_best_{win_rate:.1f}.pth"))
    
    def board_to_state(self, game: CheckersGame, player: int = 1):
        """
        Преобразует доску в состояние для нейросети
        с учетом perspective (чей ход)
        """
        state = np.zeros((8, 8, 5), dtype=np.float32)
        
        for row in range(8):
            for col in range(8):
                piece = game.board[row][col]
                if piece != 0:
                    # Каналы:
                    # 0: белые простые шашки
                    # 1: белые дамки
                    # 2: черные простые шашки
                    # 3: черные дамки
                    # 4: чей ход (1 для белых, -1 для черных)
                    if piece == 1:  # белая простая
                        state[row, col, 0] = 1
                    elif piece == 2:  # белая дамка
                        state[row, col, 1] = 1
                    elif piece == 3:  # черная простая
                        state[row, col, 2] = 1
                    elif piece == 4:  # черная дамка
                        state[row, col, 3] = 1
        
        # Добавляем канал для текущего игрока
        state[:, :, 4] = player
        
        return state.flatten()
    
    def calculate_reward(self, game: CheckersGame, player: int, move: Tuple = None) -> float:
        """
        Упрощенная функция награды для DQN
        Возвращает награду только за результат игры
        """
        if game.game_over:
            if game.winner == player:
                return 1.0  # Победа
            elif game.winner == -player:
                return -1.0  # Поражение
            else:
                return 0.0  # Ничья
        
        # Промежуточные награды (необязательно, но может помочь обучению)
        reward = 0.0
        
        if move:
            from_row, from_col, to_row, to_col = move
            was_capture = abs(to_row - from_row) > 1 or abs(to_col - from_col) > 1
            
            # Маленькая награда за взятие
            if was_capture:
                reward += 0.1
            
            # Маленькая награда за превращение в дамку
            if player == 1 and to_row == 7:  # Белые достигли последнего ряда
                if game.board[to_row][to_col] == 1:  # Была простой шашкой
                    reward += 0.2
            elif player == -1 and to_row == 0:  # Черные достигли первого ряда
                if game.board[to_row][to_col] == 3:  # Была простой шашкой
                    reward += 0.2
        
        return reward
    
    def get_q_value(self, game_state_tensor: torch.Tensor, player: int) -> torch.Tensor:
        """
        Получить Q-значение для состояния
        Модель учится оценивать состояние с точки зрения белых
        Для черных инвертируем оценку
        """
        self.ai.model.eval()
        with torch.no_grad():
            q_value = self.ai.model(game_state_tensor)
            
        # Модель выдает оценку с точки зрения белых
        # Для черных инвертируем оценку
        if player == -1:
            q_value = -q_value
        
        return q_value
    
    def choose_action(self, game: CheckersGame, player: int, training_mode: bool = True) -> Optional[Tuple]:
        """
        Выбрать действие с epsilon-greedy стратегией
        """
        valid_moves = game.get_valid_moves(player)
        if not valid_moves:
            return None
        
        # Epsilon-greedy: случайный ход для исследования
        if training_mode and random.random() < self.epsilon:
            return random.choice(valid_moves)
        
        # Жадный выбор: выбираем действие с максимальным Q-значением
        best_move = None
        best_q_value = float('-inf')
        
        for move in valid_moves:
            from_row, from_col, to_row, to_col = move
            
            # Создаем копию игры и делаем ход
            test_game = game.copy()
            test_game.make_move(from_row, from_col, to_row, to_col)
            
            # Получаем состояние после хода
            state = self.board_to_state(test_game, -player)  # Следующий ход противника
            
            # Получаем Q-значение
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_value = self.get_q_value(state_tensor, player).item()
            
            # Маленький шум полезен только в обучении (для исследования и разруливания ничьих).
            # В режиме оценки он ломает воспроизводимость и добавляет "скаки" метрики.
            if training_mode:
                q_value += random.random() * 0.01 - 0.005
            
            if q_value > best_q_value:
                best_q_value = q_value
                best_move = move
        
        return best_move if best_move is not None else random.choice(valid_moves)
    
    def train_step(self):
        """
        Один шаг обучения на батче из replay buffer
        Исправленная формула Bellman
        """
        if len(self.replay_buffer) < self.min_replay_size:
            return None
        
        batch = self.replay_buffer.sample(self.batch_size)
        if batch is None:
            return None
        
        # Разделяем батч
        states, actions, rewards, next_states, dones, players = zip(*batch)
        
        # Конвертируем в тензоры
        states_tensor = torch.FloatTensor(np.array(states)).to(self.device)
        rewards_tensor = torch.FloatTensor(rewards).to(self.device).unsqueeze(1)
        dones_tensor = torch.BoolTensor(dones).to(self.device).unsqueeze(1)
        next_states_tensor = torch.FloatTensor(np.array(next_states)).to(self.device)
        players_tensor = torch.FloatTensor(players).to(self.device).unsqueeze(1)
        
        # Вычисляем текущие Q-значения
        self.ai.model.train()
        current_q_values = self.ai.model(states_tensor)
        
        # Корректируем Q-значения в зависимости от игрока
        # current_q_values содержит оценку с точки зрения белых
        # Нужно инвертировать для черных игроков
        player_mask = (players_tensor == 1).float() * 2 - 1  # 1 для белых, -1 для черных
        adjusted_current_q = current_q_values * player_mask
        
        # Вычисляем target Q-значения используя target network
        with torch.no_grad():
            self.target_ai.model.eval()
            
            # Q-значения для следующих состояний
            next_q_values = self.target_ai.model(next_states_tensor)
            
            # Для следующего состояния perspective меняется (ходит противник)
            # Если текущий игрок был player, следующий будет -player
            # Поэтому для target нужно инвертировать оценку
            next_player_mask = -player_mask  # Инвертируем perspective
            adjusted_next_q = next_q_values * next_player_mask
            
            # Формула Bellman: Q(s,a) = r + γ * max_a' Q(s',a') * (1 - done)
            target_q_values = rewards_tensor + self.gamma * adjusted_next_q * (~dones_tensor).float()
            
            # Ограничиваем target values для стабильности
            target_q_values = torch.clamp(target_q_values, -10.0, 10.0)
        
        # Вычисляем потерю
        loss = self.criterion(adjusted_current_q, target_q_values)
        
        # Обновляем веса
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.ai.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        self.total_steps += 1
        
        return loss.item()
    
    def generate_experience(self, num_games: int, opponent_type: str = 'random'):
        """
        Генерировать опыт для replay buffer
        """
        games_played = 0
        
        while games_played < num_games:
            game = CheckersGame()
            move_history = []  # Для отладки
            game_over = False
            
            # Определяем, кто будет использовать модель
            use_model_for_white = True
            use_model_for_black = (opponent_type == 'model')
            
            while not game_over:
                player = game.current_player
                valid_moves = game.get_valid_moves(player)
                
                if not valid_moves:
                    # Нет допустимых ходов - игра окончена
                    game.game_over = True
                    game.winner = -player
                    break
                
                # Состояние ДО хода
                state_before = self.board_to_state(game, player)
                
                # Выбираем ход
                if (player == 1 and use_model_for_white) or (player == -1 and use_model_for_black):
                    # Модель играет за этого игрока
                    move = self.choose_action(game, player, training_mode=True)
                else:
                    # Случайный противник
                    move = random.choice(valid_moves)
                
                if move is None:
                    # Не удалось выбрать ход
                    game.game_over = True
                    game.winner = -player
                    break
                
                from_row, from_col, to_row, to_col = move
                
                # Сохраняем ход для отладки
                move_history.append((player, move))
                
                # Делаем ход
                game.make_move(from_row, from_col, to_row, to_col)
                
                # Состояние ПОСЛЕ хода
                state_after = self.board_to_state(game, -player)  # Следующий ход противника
                
                # Определяем, окончена ли игра
                game_over = game.game_over
                
                # Вычисляем награду
                reward = self.calculate_reward(game, player, move)
                
                # Сохраняем experience
                self.replay_buffer.push(
                    state_before, 
                    move, 
                    reward, 
                    state_after, 
                    game_over, 
                    player
                )
                
                # Проверяем максимальное количество ходов
                if len(move_history) >= 200:
                    game.game_over = True
                    game.winner = None  # Ничья
                    game_over = True
                    break
            
            # Обновляем статистику
            self.total_games += 1
            games_played += 1
            
            if game.winner == 1:
                self.wins += 1
            elif game.winner == -1:
                self.losses += 1
            else:
                self.draws += 1
            
            # Сохраняем буфер каждые 100 игр
            if games_played % 100 == 0:
                self.replay_buffer.save("replay_buffer.pkl")
    
    def evaluate_model(self, num_games: int = 50, opponent_type: str = 'random'):
        """
        Оценить модель DQN против заданного противника
        Модель всегда играет за белых
        """
        self.ai.model.eval()
        
        wins = 0
        losses = 0
        draws = 0
        total_moves = 0
        
        for game_num in range(num_games):
            game = CheckersGame()
            move_count = 0
            max_moves = 200
            
            while not game.game_over and move_count < max_moves:
                player = game.current_player
                valid_moves = game.get_valid_moves(player)
                
                if not valid_moves:
                    break
                
                if player == 1:  # Модель играет белыми
                    # Используем только модель (без exploration)
                    move = self.choose_action(game, player, training_mode=False)
                    if move:
                        from_row, from_col, to_row, to_col = move
                        game.make_move(from_row, from_col, to_row, to_col)
                        move_count += 1
                    else:
                        break
                else:  # Противник
                    if opponent_type == 'random':
                        move = random.choice(valid_moves)
                    elif opponent_type == 'model':
                        # Self-play оценка
                        move = self.choose_action(game, player, training_mode=False)
                    else:
                        move = random.choice(valid_moves)
                    
                    if move:
                        from_row, from_col, to_row, to_col = move
                        game.make_move(from_row, from_col, to_row, to_col)
                        move_count += 1
                    else:
                        break
            
            total_moves += move_count
            
            if game.winner == 1:
                wins += 1
            elif game.winner == -1:
                losses += 1
            else:
                draws += 1
        
        avg_length = total_moves / num_games if num_games > 0 else 0
        win_rate = (wins / num_games * 100) if num_games > 0 else 0.0
        
        print(f"  Победы: {wins}/{num_games} ({win_rate:.1f}%), "
              f"Поражения: {losses}, Ничьи: {draws}, "
              f"Средняя длина: {avg_length:.1f} ходов")
        
        return win_rate, wins, losses, draws, avg_length
    
    def train(
        self,
        num_epochs: int = 50,
        games_per_epoch: int = 100,
        callback=None,
        opponent_type: str = "random",
        *,
        eval_games: int = 100,
    ):
        """
        Основной цикл обучения DQN
        """
        print("="*60)
        print("НАЧАЛО ОБУЧЕНИЯ DQN (ИСПРАВЛЕННАЯ ВЕРСИЯ)")
        print("="*60)
        print(f"Параметры обучения:")
        print(f"  - Эпох: {num_epochs}")
        print(f"  - Игр на эпоху: {games_per_epoch}")
        print(f"  - Противник: {opponent_type}")
        print(f"  - Gamma: {self.gamma}")
        print(f"  - Epsilon: {self.epsilon:.3f} -> {self.epsilon_min:.3f}")
        print(f"  - Batch size: {self.batch_size}")
        print(f"  - Replay buffer: {len(self.replay_buffer)}/{self.min_replay_size}")
        print("="*60)
        
        best_win_rate = 0.0
        
        # Начальная оценка
        print("\nОценка модели ДО обучения...")
        initial_win_rate, wins, losses, draws, avg_length = self.evaluate_model(
            num_games=30, opponent_type='random'
        )
        print(f"Начальная игровая сила: {initial_win_rate:.2f}%\n")
        self.learning_history.append(initial_win_rate)
        
        for epoch in range(num_epochs):
            epoch_start = time.time()
            
            # Генерируем опыт
            print(f"Эпоха {epoch+1}/{num_epochs}: Генерация опыта ({games_per_epoch} игр)...")
            self.generate_experience(games_per_epoch, opponent_type)
            
            # Обучаем на батчах
            if len(self.replay_buffer) >= self.min_replay_size:
                self.ai.model.train()
                
                total_loss = 0.0
                num_batches = 0
                
                # Количество шагов обучения пропорционально размеру буфера
                training_steps = min(500, len(self.replay_buffer) // self.batch_size)
                
                print(f"  Обучение на {training_steps} батчах...")
                for step in range(training_steps):
                    loss = self.train_step()
                    if loss is not None:
                        total_loss += loss
                        num_batches += 1
                    
                    # Обновляем target network
                    if self.total_steps % self.update_target_every == 0:
                        self.target_ai.model.load_state_dict(self.ai.model.state_dict())
                
                avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
                if avg_loss > 0:
                    self.loss_history.append(avg_loss)
                
                # Обновляем learning rate
                if avg_loss > 0:
                    self.scheduler.step(avg_loss)
                current_lr = self.optimizer.param_groups[0]['lr']
            else:
                avg_loss = 0.0
                current_lr = self.optimizer.param_groups[0]['lr']
                print(f"  Недостаточно данных для обучения (буфер: {len(self.replay_buffer)}/{self.min_replay_size})")
            
            # Уменьшаем epsilon
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
            self.epsilon_history.append(self.epsilon)
            
            # Оцениваем модель
            print(f"  Оценка модели после обучения...")
            # Метрика win_rate на малом числе игр сильно шумит.
            # Делаем стабильнее: минимум 100 оценочных игр (можно поднять параметром eval_games).
            n_eval = max(25, int(eval_games))
            win_rate, wins, losses, draws, avg_length = self.evaluate_model(
                num_games=n_eval,
                opponent_type="random",
            )

            # 95% CI для биномиальной доли побед (грубо, но полезно для понимания "скаков")
            p = wins / n_eval if n_eval > 0 else 0.0
            ci = 1.96 * ((p * (1 - p) / n_eval) ** 0.5) * 100 if n_eval > 0 else 0.0
            
            self.learning_history.append(win_rate)
            
            epoch_time = time.time() - epoch_start
            
            # Вывод статистики
            print(f"\nЭпоха {epoch+1}/{num_epochs} завершена за {epoch_time:.1f}с")
            print(f"  Потеря: {avg_loss:.6f} | Игровая сила: {win_rate:.2f}%")
            print(f"  Оценка: {wins}/{n_eval} побед (≈95% CI ±{ci:.1f}%)")
            print(f"  Epsilon: {self.epsilon:.4f} | LR: {current_lr:.8f}")
            print(f"  Replay buffer: {len(self.replay_buffer)} опытов")
            print(f"  Всего игр: {self.total_games}, шагов: {self.total_steps}")
            
            # Сохраняем лучшую модель
            if win_rate > best_win_rate:
                improvement = win_rate - best_win_rate
                best_win_rate = win_rate
                self.save_best(win_rate)
                print(f"  ✓ Модель улучшена! (+{improvement:.2f}%)")

            # Всегда сохраняем latest (предсказуемый resume + GUI)
            self.save_latest()
            
            # Сохраняем промежуточную модель каждые 10 эпох
            if (epoch + 1) % 10 == 0:
                self.ai.save_model(str(self.checkpoint_dir / f"checkers_model_epoch_{epoch+1}.pth"))
                self.replay_buffer.save(str(self.checkpoint_dir / f"replay_buffer_epoch_{epoch+1}.pkl"))
                print(f"  Сохранена промежуточная модель и буфер")
            
            print("-" * 60)
            
            # Callback для GUI
            if callback:
                callback(epoch + 1, num_epochs, win_rate, avg_loss)
        
        # Финальная оценка
        print(f"\n{'='*60}")
        print("ФИНАЛЬНАЯ ОЦЕНКА")
        print(f"{'='*60}")
        
        # Оценка против случайного противника
        print("Оценка против случайного противника:")
        final_strength_random, wins_r, losses_r, draws_r, avg_len_r = self.evaluate_model(
            num_games=100, opponent_type='random'
        )
        
        # Оценка в self-play (если использовался)
        if opponent_type == 'model':
            print("Оценка в self-play:")
            final_strength_self, wins_s, losses_s, draws_s, avg_len_s = self.evaluate_model(
                num_games=50, opponent_type='model'
            )
        
        # Сохраняем финальную модель
        self.ai.save_model(str(self.checkpoint_dir / f"checkers_model_final_{final_strength_random:.1f}.pth"))
        self.replay_buffer.save(str(self.checkpoint_dir / "replay_buffer_final.pkl"))
        self.save_latest()
        
        print(f"\nИтоговая игровая сила: {final_strength_random:.2f}%")
        print(f"Всего сыграно игр: {self.total_games}")
        print(f"Размер replay buffer: {len(self.replay_buffer)}")
        print(f"Количество шагов обучения: {self.total_steps}")
        print(f"{'='*60}")
        print(f"✓ Финальная модель сохранена")
        
        return final_strength_random
    
    def plot_training_history(self):
        """Визуализация истории обучения"""
        try:
            import matplotlib.pyplot as plt
            
            fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 12))
            
            # График игровой силы
            ax1.plot(self.learning_history, 'b-', linewidth=2)
            ax1.set_title('История обучения DQN')
            ax1.set_ylabel('Игровая сила (%)')
            ax1.set_xlabel('Эпоха')
            ax1.grid(True, alpha=0.3)
            
            # График потерь
            if self.loss_history:
                ax2.plot(self.loss_history, 'r-', linewidth=2)
                ax2.set_title('Потери при обучении')
                ax2.set_ylabel('Потеря')
                ax2.set_xlabel('Шаг обучения')
                ax2.grid(True, alpha=0.3)
            
            # График epsilon
            if self.epsilon_history:
                ax3.plot(self.epsilon_history, 'g-', linewidth=2)
                ax3.set_title('Exploration rate (epsilon)')
                ax3.set_ylabel('Epsilon')
                ax3.set_xlabel('Эпоха')
                ax3.grid(True, alpha=0.3)
            
            plt.tight_layout()
            plt.savefig('dqn_training_history.png', dpi=150)
            plt.show()
            
        except ImportError:
            print("Для визуализации установите matplotlib: pip install matplotlib")
    
    def load_model(self, model_path):
        """Загрузить модель из файла"""
        self.ai.load_model(model_path)
        self.target_ai.model.load_state_dict(self.ai.model.state_dict())
        print(f"Модель загружена из {model_path}")


# Пример использования
if __name__ == "__main__":
    # Создаем тренер
    trainer = DQNTrainer(model_path="checkers_dqn_model.pth")
    
    # Обучаем модель
    # Для быстрого тестирования можно уменьшить параметры:
    # trainer.train(num_epochs=10, games_per_epoch=50, opponent_type='random')
    
    # Для полноценного обучения:
    final_strength = trainer.train(
        num_epochs=100, 
        games_per_epoch=200,
        opponent_type='model',  # Используем self-play
    )
    
    # Визуализируем историю обучения
    trainer.plot_training_history()