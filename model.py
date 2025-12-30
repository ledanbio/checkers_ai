"""
Модель для игры в шашки
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import random
import time


class CheckersModel(nn.Module):
    def __init__(self, input_size=320, hidden_size=512):
        super(CheckersModel, self).__init__()
        # Улучшенная архитектура с residual connections
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, hidden_size)
        self.fc4 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc5 = nn.Linear(hidden_size // 2, hidden_size // 4)
        self.fc6 = nn.Linear(hidden_size // 4, 1)
        
        self.relu = nn.ReLU()
        self.dropout1 = nn.Dropout(0.2)
        self.dropout2 = nn.Dropout(0.3)
        # Используем LayerNorm вместо BatchNorm для стабильности
        self.ln1 = nn.LayerNorm(hidden_size)
        self.ln2 = nn.LayerNorm(hidden_size)
        
        # Инициализация весов
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Инициализация весов для лучшей сходимости"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # Первый блок с layer normalization
        x = self.fc1(x)
        x = self.ln1(x)
        x = self.relu(x)
        x = self.dropout1(x)
        
        # Residual-like блок
        residual = x
        x = self.fc2(x)
        x = self.ln2(x)
        x = self.relu(x)
        x = self.dropout1(x)
        x = self.fc3(x)
        x = x + residual  # Residual connection
        x = self.relu(x)
        x = self.dropout2(x)
        
        # Финальные слои
        x = self.relu(self.fc4(x))
        x = self.dropout2(x)
        x = self.relu(self.fc5(x))
        x = self.fc6(x)
        
        # Tanh для ограничения выхода в диапазоне [-1, 1]
        x = torch.tanh(x)
        return x


class CheckersAI:
    def __init__(self, model_path=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CheckersModel().to(self.device)
        self.model_path = model_path or "checkers_model.pth"
        self.accuracy = 0.0
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
        else:
            self.accuracy = 0.0
    
    def save_model(self, filepath="checkers_model.pth"):
        """Сохранить модель"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'accuracy': self.accuracy
        }, filepath)
        print(f"Модель сохранена в {filepath}")
    
    def load_model(self, filepath="checkers_model.pth"):
        """Загрузить модель с обработкой несовместимости архитектуры"""
        try:
            checkpoint = torch.load(filepath, map_location=self.device)
            
            # Пытаемся загрузить модель
            try:
                self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
                self.accuracy = checkpoint.get('accuracy', 0.0)
                print(f"Модель загружена из {filepath} (точность: {self.accuracy:.2f}%)")
            except (RuntimeError, KeyError) as e:
                # Если архитектура несовместима, пытаемся загрузить только совместимые части
                try:
                    new_state_dict = self.model.state_dict()
                    old_state_dict = checkpoint['model_state_dict']
                    
                    # Загружаем только те слои, которые совместимы
                    loaded_layers = 0
                    for key in new_state_dict.keys():
                        if key in old_state_dict:
                            if new_state_dict[key].shape == old_state_dict[key].shape:
                                new_state_dict[key] = old_state_dict[key]
                                loaded_layers += 1
                    
                    self.model.load_state_dict(new_state_dict, strict=False)
                    self.accuracy = checkpoint.get('accuracy', 0.0)
                    
                    if loaded_layers > 0:
                        print(f"Загружено {loaded_layers} совместимых слоев из старой модели (точность: {self.accuracy:.2f}%)")
                    else:
                        print("Архитектура модели изменилась, создана новая модель")
                        self.accuracy = 0.0
                        
                except Exception as e2:
                    print(f"Не удалось загрузить модель: {e2}")
                    print("Создана новая модель с нуля")
                    self.accuracy = 0.0
                    
        except FileNotFoundError:
            print(f"Файл {filepath} не найден, создана новая модель")
            self.accuracy = 0.0
        except Exception as e:
            print(f"Ошибка загрузки модели: {e}")
            print("Создана новая модель с нуля")
            self.accuracy = 0.0
    
    class _SearchTimeout(Exception):
        """Internal exception to stop search on time limit."""
        pass

    def get_move(self, game, player, depth=1, *, time_limit: float | None = None, max_depth: int | None = None):
        """
        Выбрать лучший ход для игрока.

        По умолчанию работает как раньше (фиксированная глубина `depth`).
        Если задать `time_limit` (сек) или `max_depth`, включается усиленный режим:
        итеративное углубление + alpha-beta + сортировка ходов + кэш позиций,
        чтобы ИИ играл сильнее и не фризил GUI.
        """
        valid_moves = game.get_valid_moves(player)
        if not valid_moves:
            return None
        
        # Если есть только один ход, возвращаем его
        if len(valid_moves) == 1:
            return valid_moves[0]
        
        # Быстрый режим (старое поведение)
        if time_limit is None and max_depth is None:
            moves_to_evaluate = self._order_moves(game, player, valid_moves)
            return self._get_move_fixed_depth(game, player, depth, moves_to_evaluate)

        # Усиленный режим: iterative deepening с таймаутом
        deadline = None if time_limit is None else (time.perf_counter() + max(0.01, float(time_limit)))
        depth_cap = int(max_depth) if max_depth is not None else max(1, int(depth))
        tt: dict[tuple[bytes, int, int], tuple[int, float]] = {}

        ordered_root = self._order_moves(game, player, valid_moves)
        best_move = ordered_root[0]
        best_score = float("-inf")

        for d in range(1, depth_cap + 1):
            try:
                cur_best_move = best_move
                cur_best_score = float("-inf")
                alpha = float("-inf")
                beta = float("inf")

                for move in ordered_root:
                    if deadline is not None and time.perf_counter() >= deadline:
                        raise self._SearchTimeout()

                    test_game = game.copy()
                    test_game.make_move(*move)
                    opponent_score = self._minimax(
                        test_game,
                        -player,
                        d - 1,
                        alpha=float("-inf"),
                        beta=float("inf"),
                        tt=tt,
                        deadline=deadline,
                    )
                    score = -opponent_score

                    if score > cur_best_score:
                        cur_best_score = score
                        cur_best_move = move

                    alpha = max(alpha, score)
                    if beta <= alpha:
                        break

                best_move, best_score = cur_best_move, cur_best_score
                # PV first: помогает отсечениям на следующей глубине
                ordered_root = [best_move] + [m for m in ordered_root if m != best_move]

            except self._SearchTimeout:
                break

        return best_move

    def _get_move_fixed_depth(self, game, player, depth, moves_to_evaluate):
        """Старый режим: фиксированная глубина (но с чуть лучшей сортировкой ходов)."""
        
        best_move = None
        best_score = float('-inf')
        best_capture_chain = 0  # Количество последовательных взятий
        
        for move in moves_to_evaluate:
            from_row, from_col, to_row, to_col = move
            # Создаем копию игры для оценки хода
            test_game = game.copy()
            player_before = test_game.current_player
            
            # Проверяем, является ли этот ход взятием
            is_capture_move = abs(to_row - from_row) > 1 or abs(to_col - from_col) > 1
            
            test_game.make_move(from_row, from_col, to_row, to_col)
            
            # Проверяем, можно ли продолжить бить
            capture_chain = 0
            if test_game.current_player == player_before:
                # Это было взятие, проверяем возможность продолжения
                continuation_moves = test_game.get_valid_moves(player)
                continuation_captures = [m for m in continuation_moves 
                                       if abs(m[2] - m[0]) > 1 or abs(m[3] - m[1]) > 1]
                if continuation_captures:
                    capture_chain = 1  # Есть возможность продолжить бить
            
            # Оцениваем позицию с учетом ответа противника
            if depth > 0:
                # Оцениваем позицию после хода противника
                # Minimax инвертирует оценку противника внутри себя
                opponent_score = self._minimax(test_game, -player, depth - 1, alpha=float('-inf'), beta=float('inf'))
                # Инвертируем оценку противника для текущего игрока
                score = -opponent_score
            else:
                # Только оценка текущей позиции для ИГРОКА (player)
                state = test_game.get_state()
                score = self.evaluate_position_enhanced(test_game, state, player)
            
            # Бонус за взятия, особенно множественные
            # ВАЖНО: бонус должен увеличивать оценку для обоих игроков
            # Для белых (player=1) оценка положительная, бонус положительный -> увеличивает
            # Для черных (player=-1) оценка отрицательная, бонус должен быть положительным -> делает менее отрицательной
            if is_capture_move:
                capture_bonus = 2.0  # Базовый бонус за взятие
                if capture_chain > 0:
                    capture_bonus += 3.0  # Дополнительный бонус за возможность множественного взятия
                # Бонус всегда положительный, увеличивает оценку для обоих игроков
                score += capture_bonus
            
            # Предпочитаем ходы с большим количеством возможных взятий
            if score > best_score or (score == best_score and capture_chain > best_capture_chain):
                best_score = score
                best_move = move
                best_capture_chain = capture_chain
        
        return best_move

    def _order_moves(self, game, player, moves):
        """Сортировка ходов для усиления alpha-beta (взятия/дамка/центр)."""
        def key(m):
            fr, fc, tr, tc = m
            is_capture = 1 if (abs(tr - fr) > 1 or abs(tc - fc) > 1) else 0
            # превращение в дамку
            promote = 0
            piece = game.board[fr][fc]
            if player == 1 and tr == 7 and piece == 1:
                promote = 1
            elif player == -1 and tr == 0 and piece == 3:
                promote = 1
            # центр
            center = 1 if (2 <= tr <= 5 and 2 <= tc <= 5) else 0
            return (is_capture, promote, center)

        return sorted(moves, key=key, reverse=True)
    
    def _minimax(self, game, player, depth, alpha, beta, tt=None, deadline=None):
        """Мини-макс алгоритм с альфа-бета отсечением (+ опционально кэш + таймаут)."""
        if deadline is not None and time.perf_counter() >= deadline:
            raise self._SearchTimeout()

        if tt is not None:
            k = (game.board.tobytes(), player, depth)
            cached = tt.get(k)
            if cached is not None:
                cached_depth, cached_val = cached
                if cached_depth >= depth:
                    return cached_val

        if game.game_over or depth == 0:
            state = game.get_state()
            val = self.evaluate_position_enhanced(game, state, player)
            if tt is not None:
                tt[(game.board.tobytes(), player, depth)] = (depth, val)
            return val
        
        valid_moves = game.get_valid_moves(player)
        if not valid_moves:
            # Нет ходов - проигрышная позиция для текущего игрока
            # Если player=1 (белые) нет ходов -> плохо для белых -> очень отрицательная оценка
            # Если player=-1 (черные) нет ходов -> хорошо для белых -> очень положительная оценка
            return -1000.0 if player == 1 else 1000.0
        
        # Максимизируем оценку для текущего игрока
        # Для белых (player=1) оценка положительная, максимизируем
        # Для черных (player=-1) оценка отрицательная, максимизируем (делаем менее отрицательной)
        max_score = float('-inf')
        for move in self._order_moves(game, player, valid_moves):
            if deadline is not None and time.perf_counter() >= deadline:
                raise self._SearchTimeout()
            test_game = game.copy()
            test_game.make_move(*move)
            # Оцениваем позицию после хода противника
            # Противник будет максимизировать свою оценку
            opponent_score = self._minimax(test_game, -player, depth - 1, alpha, beta, tt=tt, deadline=deadline)
            # Инвертируем оценку противника для текущего игрока
            # Если противник получил хорошую оценку (для него), это плохо для нас
            score = -opponent_score
            max_score = max(max_score, score)
            alpha = max(alpha, score)
            if beta <= alpha:
                break  # Альфа-бета отсечение
        if tt is not None:
            tt[(game.board.tobytes(), player, depth)] = (depth, max_score)
        return max_score
    
    def evaluate_position_enhanced(self, game, state, player):
        """Улучшенная оценка позиции: комбинация модели и эвристик"""
        # Оценка от нейронной сети
        model_score = self.evaluate_position(state, player)
        
        # Эвристическая оценка
        heuristic_score = self._heuristic_evaluation(game, player)
        
        # Комбинируем оценки (70% модель, 30% эвристика)
        combined_score = 0.7 * model_score + 0.3 * heuristic_score
        
        return combined_score
    
    def _heuristic_evaluation(self, game, player):
        """Эвристическая оценка позиции"""
        score = 0.0
        board = game.board
        
        # Подсчет шашек и дамок
        white_pieces = 0
        white_kings = 0
        black_pieces = 0
        black_kings = 0
        
        # Контроль центра
        center_control = 0
        
        for row in range(8):
            for col in range(8):
                piece = board[row][col]
                
                if piece == 1:  # WHITE
                    white_pieces += 1
                    # Бонус за продвижение вперед
                    # Белые ходят "вниз" (row растёт) → чем дальше продвинулись, тем лучше для белых
                    score += row * 0.1
                elif piece == 2:  # WHITE_KING
                    white_kings += 1
                elif piece == 3:  # BLACK
                    black_pieces += 1
                    # Черные ходят "вверх" (row уменьшается) → чем ближе к 0, тем лучше для черных
                    score -= (7 - row) * 0.1
                elif piece == 4:  # BLACK_KING
                    black_kings += 1
                
                # Контроль центра
                if 2 <= row <= 5 and 2 <= col <= 5:
                    if piece in [1, 2]:
                        center_control += 0.2
                    elif piece in [3, 4]:
                        center_control -= 0.2
        
        # Бонус за количество шашек
        piece_difference = (white_pieces + white_kings * 3) - (black_pieces + black_kings * 3)
        score += piece_difference * 0.5
        
        # Бонус за контроль центра
        score += center_control
        
        # Бонус за безопасность (шашки не под ударом)
        safety_bonus = self._calculate_safety(game, player)
        score += safety_bonus * 0.3
        
        # Умножаем на player для правильной оценки
        return score * player
    
    def _calculate_safety(self, game, player):
        """Оценить безопасность позиции (сколько шашек под ударом)"""
        safety = 0.0
        board = game.board
        
        enemy_player = -player
        enemy_moves = game.get_valid_moves(enemy_player)
        
        # Создаем множество позиций, которые могут быть взяты
        threatened_positions = set()
        
        for move in enemy_moves:
            from_row, from_col, to_row, to_col = move
            # Если это взятие
            if abs(to_row - from_row) == 2:
                # Обычная шашка - взятие на 2 клетки
                captured_row = (from_row + to_row) // 2
                captured_col = (from_col + to_col) // 2
                threatened_positions.add((captured_row, captured_col))
            elif abs(to_row - from_row) > 2:
                # Дамка - находим шашку на пути
                dr = 1 if to_row > from_row else -1
                dc = 1 if to_col > from_col else -1
                for d in range(1, abs(to_row - from_row)):
                    check_row = from_row + d * dr
                    check_col = from_col + d * dc
                    piece = board[check_row][check_col]
                    if piece > 0:
                        threatened_positions.add((check_row, check_col))
                        break
        
        # Подсчитываем наши шашки под ударом
        for row, col in threatened_positions:
            piece = board[row][col]
            if (player == 1 and piece in [1, 2]) or (player == -1 and piece in [3, 4]):
                if piece in [2, 4]:  # Дамка под ударом - больше штраф
                    safety -= 2.0
                else:
                    safety -= 1.0
        
        return safety
    
    def evaluate_position(self, state, player):
        """Оценить позицию на доске (базовая оценка модели)"""
        self.model.eval()
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            output = self.model(state_tensor).item()
            return output * player
    
    def get_accuracy(self):
        """Получить текущую точность модели"""
        return self.accuracy