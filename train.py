"""
Обучение модели для игры в шашки
Поддерживает как классическое обучение, так и DQN
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from checkers_game import CheckersGame
from model import CheckersAI, CheckersModel
import random
from typing import List, Tuple
import time
from collections import deque
from pathlib import Path
import os


class Trainer:
    def __init__(self, model_path="checkers_model.pth"):
        self.model_path = model_path
        self.ai = CheckersAI(model_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Улучшенный оптимизатор с weight decay для регуляризации
        self.optimizer = optim.AdamW(self.ai.model.parameters(), lr=0.001, weight_decay=1e-5)
        # Комбинированная функция потерь
        self.criterion = nn.MSELoss()
        self.mse_criterion = nn.MSELoss()
        # Learning rate scheduler
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=5)

        # Единый предсказуемый контракт сохранения
        mp = Path(model_path).expanduser()
        self.checkpoint_dir = mp.resolve().parent if mp.name else Path.cwd()
        self.latest_model_path = self.checkpoint_dir / "checkers_model_latest.pth"
        self.best_model_path = self.checkpoint_dir / "checkers_model_best.pth"

    def _atomic_replace(self, tmp_path: Path, final_path: Path) -> None:
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(str(tmp_path), str(final_path))

    def save_latest(self) -> None:
        tmp = self.latest_model_path.with_suffix(self.latest_model_path.suffix + ".tmp")
        self.ai.save_model(str(tmp))
        self._atomic_replace(tmp, self.latest_model_path)

    def save_best(self, strength: float) -> None:
        tmp = self.best_model_path.with_suffix(self.best_model_path.suffix + ".tmp")
        self.ai.save_model(str(tmp))
        self._atomic_replace(tmp, self.best_model_path)
        # Исторический файл
        self.ai.save_model(str(self.checkpoint_dir / f"checkers_model_best_{strength:.1f}.pth"))
    
    def generate_training_data(self, num_games=100, use_self_play=False, use_model=False):
        """Генерировать данные для обучения с улучшенной стратегией"""
        training_data = []
        games_with_data = 0
        total_moves = 0
        short_games = 0
        
        # Используем epsilon-greedy стратегию для разнообразия
        epsilon = 0.2 if use_model else 1.0  # 20% использования модели, 80% случайных ходов
        
        for game_num in range(num_games):
            game = CheckersGame()
            game_history = []
            move_count = 0
            max_moves = 200
            
            while not game.game_over and move_count < max_moves:
                player = game.current_player
                valid_moves = game.get_valid_moves(player)
                
                if not valid_moves:
                    break
                
                # Приоритет взятиям - если есть взятия, выбираем их
                captures = [m for m in valid_moves if abs(m[2] - m[0]) > 1 or abs(m[3] - m[1]) > 1]
                moves_to_choose = captures if captures else valid_moves
                
                # Выбираем ход: либо используем модель, либо случайный
                if use_model and use_self_play and random.random() > epsilon:
                    # Используем модель для выбора хода
                    move = self.ai.get_move(game, player)
                    if move is None or move not in moves_to_choose:
                        move = random.choice(moves_to_choose)
                else:
                    # Случайный ход, но с приоритетом взятиям
                    move = random.choice(moves_to_choose)
                
                from_row, from_col, to_row, to_col = move
                
                # Сохраняем состояние до хода
                state_before = game.get_state()
                was_capture = abs(to_row - from_row) > 1 or abs(to_col - from_col) > 1
                
                if not game.make_move(from_row, from_col, to_row, to_col):
                    continue
                
                game_history.append((state_before, player, move_count, was_capture))
                move_count += 1
            
            total_moves += move_count
            
            # Определяем результат игры с учетом материального преимущества
            if game.winner:
                result = 1.0 if game.winner == 1 else -1.0
                
                # Учитываем материальное преимущество
                white_pieces = sum(1 for row in range(8) for col in range(8) 
                                 if game.board[row][col] in [1, 2])
                black_pieces = sum(1 for row in range(8) for col in range(8) 
                                 if game.board[row][col] in [3, 4])
                
                piece_diff = white_pieces - black_pieces
                # Усиливаем результат при большом материальном преимуществе
                if game.winner == 1 and piece_diff > 3:
                    result = 1.2  # Бонус за решительную победу
                elif game.winner == -1 and piece_diff < -3:
                    result = -1.2
            else:
                result = 0.0
            
            # Добавляем данные с результатом, используя улучшенное временное дисконтирование
            # Более поздние ходы и взятия имеют больший вес
            if len(game_history) >= 4:  # Минимум 4 хода для валидной игры
                games_with_data += 1
                total_game_moves = len(game_history)
                for idx, item in enumerate(game_history):
                    if len(item) == 4:
                        state, player, move_num, was_capture = item
                    else:
                        # Обратная совместимость
                        state, player, move_num = item[:3]
                        was_capture = False
                    
                    # Временное дисконтирование: более поздние ходы важнее
                    discount = 0.98 ** (total_game_moves - move_num)  # Меньше дисконтирование
                    
                    # Бонус за взятия
                    capture_bonus = 1.1 if was_capture else 1.0
                    
                    target = result * player * discount * capture_bonus
                    # Ограничиваем целевое значение
                    target = max(-1.5, min(1.5, target))
                    training_data.append((state, target))
            else:
                short_games += 1
        
        avg_moves = total_moves / num_games if num_games > 0 else 0
        
        if len(training_data) == 0:
            print(f"Предупреждение: не удалось сгенерировать данные из {num_games} игр")
            print(f"Среднее количество ходов на игру: {avg_moves:.1f}")
            print(f"Игр без данных: {short_games}")
            print("Проверьте логику игры или увеличьте количество игр")
        else:
            print(f"Сгенерировано {len(training_data)} примеров из {games_with_data} игр (из {num_games} сыгранных)")
            print(f"Среднее количество ходов на игру: {avg_moves:.1f}")
        
        return training_data
    
    def train(self, num_epochs=50, num_games=100, callback=None, use_self_play=False):
        """Обучить модель с улучшенными техниками"""
        print("Генерация данных для обучения...")
        
        # Генерируем данные с улучшенной стратегией
        training_data = self.generate_training_data(num_games, use_self_play=use_self_play, use_model=use_self_play)
        
        if len(training_data) == 0:
            print("Не удалось сгенерировать данные для обучения")
            print("Попробуйте увеличить количество игр или проверьте логику игры")
            return 0.0
        
        print(f"Сгенерировано {len(training_data)} примеров")
        
        # Улучшенный размер батча (адаптивный)
        batch_size = min(64, len(training_data) // 10) if len(training_data) > 100 else 32
        num_batches = len(training_data) // batch_size
        
        if num_batches == 0:
            print("Недостаточно данных для обучения")
            return 0.0
        
        best_game_strength = 0.0  # Игровая сила вместо точности предсказания
        best_loss = float('inf')
        patience = 5  # Уменьшено для более частой оценки
        patience_counter = 0
        loss_history = deque(maxlen=10)
        no_improvement_epochs = 0
        
        for epoch in range(num_epochs):
            self.ai.model.train()
            random.shuffle(training_data)
            
            total_loss = 0.0
            correct_predictions = 0
            total_predictions = 0
            
            # Обучение с батчами
            for batch_idx in range(num_batches):
                batch = training_data[batch_idx * batch_size:(batch_idx + 1) * batch_size]
                
                states = torch.FloatTensor([item[0] for item in batch]).to(self.device)
                targets = torch.FloatTensor([item[1] for item in batch]).to(self.device).unsqueeze(1)
                
                self.optimizer.zero_grad()
                outputs = self.ai.model(states)
                
                # Улучшенная функция потерь - учитываем не только знак, но и величину
                mse_loss = self.mse_criterion(outputs, targets)
                
                # Штраф за неправильный знак (более важный)
                sign_loss = torch.mean(torch.clamp(-outputs * targets, min=0.0))  # Штраф если знаки разные
                
                # Регуляризация для больших отклонений
                reg_loss = torch.mean(torch.abs(outputs - targets))
                
                # Комбинированная потеря с большим весом на правильность знака
                loss = mse_loss + 2.0 * sign_loss + 0.1 * reg_loss
                
                loss.backward()
                
                # Gradient clipping для стабильности
                torch.nn.utils.clip_grad_norm_(self.ai.model.parameters(), max_norm=1.0)
                
                self.optimizer.step()
                
                total_loss += loss.item()
                
                # Подсчет точности (предсказание знака) - только для информации
                predictions = torch.sign(outputs)
                correct = (predictions == torch.sign(targets)).sum().item()
                correct_predictions += correct
                total_predictions += len(batch)
            
            accuracy = (correct_predictions / total_predictions * 100) if total_predictions > 0 else 0.0
            avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
            
            # Обновляем learning rate scheduler
            self.scheduler.step(avg_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Оценка игровой силы каждые 3 эпохи или в конце
            game_strength = 0.0
            if (epoch + 1) % 3 == 0 or epoch == num_epochs - 1:
                # Быстрая оценка игровой силы
                game_strength, wins, losses, draws, avg_length = self.evaluate_model(num_games=30, opponent_type='random')
                print(f"  -> Игровая сила: {game_strength:.2f}% (побед: {wins}, поражений: {losses})")
                
                # Сохраняем модель только при улучшении игровой силы
                if game_strength > best_game_strength:
                    improvement = game_strength - best_game_strength
                    best_game_strength = game_strength
                    self.save_best(game_strength)
                    patience_counter = 0
                    no_improvement_epochs = 0
                    print(f"  ✓ Модель улучшена! Новая игровая сила: {game_strength:.2f}% (+{improvement:.2f}%)")
                else:
                    patience_counter += 1
                    no_improvement_epochs += 1
                
                # Всегда обновляем latest (чтобы GUI/следующий запуск подхватывали последнее состояние)
                self.save_latest()
            
            if avg_loss < best_loss:
                best_loss = avg_loss
            
            loss_history.append(avg_loss)
            
            # Обучение продолжается до конца всех эпох
            # Early stopping отключен для полного обучения
            
            if callback:
                # Передаем игровую силу вместо точности предсказания
                display_accuracy = game_strength if game_strength > 0 else accuracy
                callback(epoch + 1, num_epochs, display_accuracy, avg_loss)
            else:
                strength_info = f", Игровая сила: {game_strength:.2f}%" if game_strength > 0 else ""
                print(f"Эпоха {epoch + 1}/{num_epochs}, Точность предсказания: {accuracy:.2f}%, Потеря: {avg_loss:.4f}{strength_info}, LR: {current_lr:.6f}")
        
        # Финальная оценка с ужесточенными критериями
        final_strength, wins, losses, draws, avg_length = self.evaluate_model(num_games=100, opponent_type='random')
        print(f"\n{'='*60}")
        print(f"ФИНАЛЬНАЯ ОЦЕНКА МОДЕЛИ")
        print(f"{'='*60}")
        print(f"Игровая сила: {final_strength:.2f}%")
        print(f"  Побед: {wins}, Поражений: {losses}, Ничьих: {draws}")
        print(f"  Средняя длина игры: {avg_length:.1f} ходов")
        print(f"  Процент побед: {(wins / (wins + losses + draws) * 100) if (wins + losses + draws) > 0 else 0:.2f}%")
        print(f"{'='*60}")
        
        # Сохраняем финальную модель только если она лучше
        if final_strength > best_game_strength:
            self.ai.save_model(f"checkers_model_final_{final_strength:.1f}.pth")
            self.save_latest()
            print(f"✓ Финальная модель сохранена (игровая сила: {final_strength:.2f}%)")
        else:
            print(f"⚠ Финальная модель не лучше лучшей ({best_game_strength:.2f}%), сохранена предыдущая")
            # даже если финал не лучше, всё равно фиксируем latest на текущих весах
            self.save_latest()
        
        return final_strength
    
    def evaluate_model(self, num_games=50, opponent_type='random'):
        """Оценить модель с ужесточенными критериями"""
        wins = 0
        losses = 0
        draws = 0
        total_moves = 0
        avg_game_length = 0
        decisive_wins = 0  # Победы с большим преимуществом
        quick_losses = 0  # Быстрые поражения (менее 20 ходов)
        material_advantage_wins = 0  # Победы с материальным преимуществом
        
        for _ in range(num_games):
            game = CheckersGame()
            move_count = 0
            max_moves = 200
            initial_pieces = 12  # Начальное количество шашек у каждого игрока
            
            while not game.game_over and move_count < max_moves:
                player = game.current_player
                valid_moves = game.get_valid_moves(player)
                
                if not valid_moves:
                    break
                
                if player == 1:  # Модель играет белыми
                    move = self.ai.get_move(game, player)
                    if move:
                        game.make_move(*move)
                        move_count += 1
                    else:
                        break
                else:  # Противник
                    if opponent_type == 'random':
                        move = random.choice(valid_moves)
                    elif opponent_type == 'model':
                        # Модель играет против себя
                        move = self.ai.get_move(game, player)
                        if move is None:
                            move = random.choice(valid_moves)
                    else:
                        move = random.choice(valid_moves)
                    
                    game.make_move(*move)
                    move_count += 1
            
            total_moves += move_count
            
            # Подсчет шашек в конце игры
            white_pieces = 0
            black_pieces = 0
            for row in range(8):
                for col in range(8):
                    piece = game.board[row][col]
                    if piece in [1, 2]:  # WHITE, WHITE_KING
                        white_pieces += 1
                    elif piece in [3, 4]:  # BLACK, BLACK_KING
                        black_pieces += 1
            
            if game.winner == 1:
                wins += 1
                # Решительная победа (большое материальное преимущество)
                if white_pieces > black_pieces + 3:
                    decisive_wins += 1
                # Победа с материальным преимуществом
                if white_pieces > black_pieces:
                    material_advantage_wins += 1
            elif game.winner == -1:
                losses += 1
                # Быстрое поражение (плохой знак)
                if move_count < 20:
                    quick_losses += 1
            else:
                draws += 1
        
        avg_game_length = total_moves / num_games if num_games > 0 else 0
        win_rate = (wins / num_games * 100) if num_games > 0 else 0.0
        
        # Еще более ужесточенные критерии оценки
        # 1. Минимальный процент побед: 75% (вместо 65%)
        # 2. Минимальная средняя длина игры: 40 ходов (показывает стратегическое мышление)
        # 3. Максимум быстрых поражений: 5% от всех игр (вместо 10%)
        # 4. Минимум решительных побед: 30% от всех побед (вместо 20%)
        # 5. Минимум побед с материальным преимуществом: 50% от всех побед
        # 6. Максимум ничьих: 10% от всех игр
        
        min_win_rate = 75.0
        min_avg_length = 40.0
        max_quick_loss_rate = 5.0
        min_decisive_win_rate = 30.0
        min_material_advantage_rate = 50.0
        max_draw_rate = 10.0
        
        # Штрафы за несоответствие критериям (увеличены)
        penalty = 0.0
        
        if win_rate < min_win_rate:
            penalty += (min_win_rate - win_rate) * 3  # Увеличенный штраф за низкий процент побед
        if avg_game_length < min_avg_length:
            penalty += (min_avg_length - avg_game_length) * 0.8  # Увеличенный штраф за короткие игры
        if losses > 0:
            quick_loss_rate = (quick_losses / losses * 100) if losses > 0 else 0
            if quick_loss_rate > max_quick_loss_rate:
                penalty += (quick_loss_rate - max_quick_loss_rate) * 2.5  # Увеличенный штраф за быстрые поражения
        if wins > 0:
            decisive_win_rate = (decisive_wins / wins * 100) if wins > 0 else 0
            if decisive_win_rate < min_decisive_win_rate:
                penalty += (min_decisive_win_rate - decisive_win_rate) * 1.2  # Увеличенный штраф за мало решительных побед
            
            material_advantage_rate = (material_advantage_wins / wins * 100) if wins > 0 else 0
            if material_advantage_rate < min_material_advantage_rate:
                penalty += (min_material_advantage_rate - material_advantage_rate) * 1.0  # Штраф за мало побед с преимуществом
        
        # Штраф за слишком много ничьих
        draw_rate = (draws / num_games * 100) if num_games > 0 else 0
        if draw_rate > max_draw_rate:
            penalty += (draw_rate - max_draw_rate) * 1.5  # Штраф за много ничьих
        
        # Финальная оценка с учетом штрафов
        adjusted_accuracy = max(0.0, win_rate - penalty)
        
        return adjusted_accuracy, wins, losses, draws, avg_game_length

