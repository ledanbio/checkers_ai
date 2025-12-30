"""
Логика игры в шашки
"""
import numpy as np
from typing import List, Tuple, Optional
from enum import Enum


class Piece(Enum):
    EMPTY = 0
    WHITE = 1
    WHITE_KING = 2
    BLACK = 3
    BLACK_KING = 4


class CheckersGame:
    def __init__(self):
        self.board = np.zeros((8, 8), dtype=int)
        self.current_player = 1  # 1 - белые, -1 - черные
        self.game_over = False
        self.winner = None
        # Правило ничьи: если у одной стороны осталась 1 фигура, у соперника есть 15 ходов
        # (своих завершённых ходов), чтобы её взять. Иначе — ничья.
        # Также обрабатываем редкий кейс "по одной фигуре у обоих" — 30 полуходов (15 ходов на сторону).
        self._draw_target_player = None  # 1 / -1 / 0 (0 == обе стороны по 1 фигуре)
        self._draw_hunter_player = None  # 1 / -1 (кто должен взять последнюю фигуру)
        self._draw_moves_left = None  # int
        self._initialize_board()
    
    def _initialize_board(self):
        """Инициализация доски с начальной расстановкой"""
        # Черные шашки (внизу)
        for row in range(5, 8):
            for col in range(8):
                if (row + col) % 2 == 1:
                    self.board[row][col] = Piece.BLACK.value
        
        # Белые шашки (вверху)
        for row in range(0, 3):
            for col in range(8):
                if (row + col) % 2 == 1:
                    self.board[row][col] = Piece.WHITE.value
    
    def get_board(self) -> np.ndarray:
        """Возвращает текущее состояние доски"""
        return self.board.copy()
    
    def get_valid_moves(self, player: int) -> List[Tuple[int, int, int, int]]:
        """Возвращает все возможные ходы для игрока"""
        moves = []
        captures = []
        
        for row in range(8):
            for col in range(8):
                piece = self.board[row][col]
                if (player == 1 and piece in [Piece.WHITE.value, Piece.WHITE_KING.value]) or \
                   (player == -1 and piece in [Piece.BLACK.value, Piece.BLACK_KING.value]):
                    piece_moves, piece_captures = self._get_moves_for_piece(row, col, player)
                    moves.extend(piece_moves)
                    captures.extend(piece_captures)
        
        # Если есть взятия, возвращаем только их
        if captures:
            return captures
        return moves
    
    def _get_moves_for_piece(self, row: int, col: int, player: int) -> Tuple[List, List]:
        """Получить ходы для конкретной шашки"""
        moves = []
        captures = []
        piece = self.board[row][col]
        is_king = piece in [Piece.WHITE_KING.value, Piece.BLACK_KING.value]
        
        # Все возможные диагональные направления
        all_directions = [(-1, -1), (-1, 1), (1, -1), (1, 1)]
        
        # Направления движения для обычных шашек (только вперед)
        if player == 1:  # Белые
            forward_directions = [(1, -1), (1, 1)]  # Вниз
        else:  # Черные
            forward_directions = [(-1, -1), (-1, 1)]  # Вверх
        
        # Проверка обычных ходов
        if is_king:
            # Дамка может ходить на любое количество клеток по диагонали
            for dr, dc in all_directions:
                for distance in range(1, 8):
                    new_row, new_col = row + dr * distance, col + dc * distance
                    if not (0 <= new_row < 8 and 0 <= new_col < 8):
                        break
                    if self.board[new_row][new_col] != Piece.EMPTY.value:
                        break
                    moves.append((row, col, new_row, new_col))
        else:
            # Обычная шашка ходит только на одну клетку вперед
            for dr, dc in forward_directions:
                new_row, new_col = row + dr, col + dc
                if 0 <= new_row < 8 and 0 <= new_col < 8:
                    if self.board[new_row][new_col] == Piece.EMPTY.value:
                        moves.append((row, col, new_row, new_col))
        
        # Проверка взятий
        # При взятии обычные шашки могут бить во все 4 направления
        capture_directions = all_directions if not is_king else all_directions
        
        for dr, dc in capture_directions:
            if is_king:
                # Для дамки проверяем все клетки по диагонали
                for distance in range(1, 8):
                    check_row, check_col = row + dr * distance, col + dc * distance
                    if not (0 <= check_row < 8 and 0 <= check_col < 8):
                        break
                    
                    # Проверяем, есть ли вражеская шашка
                    enemy_pieces = [Piece.BLACK.value, Piece.BLACK_KING.value] if player == 1 else [Piece.WHITE.value, Piece.WHITE_KING.value]
                    if self.board[check_row][check_col] in enemy_pieces:
                        # Проверяем, что до этой клетки путь свободен
                        path_clear = True
                        for d in range(1, distance):
                            path_row = row + dr * d
                            path_col = col + dc * d
                            if self.board[path_row][path_col] != Piece.EMPTY.value:
                                path_clear = False
                                break
                        
                        if path_clear:
                            # Проверяем, свободна ли клетка за вражеской шашкой
                            jump_row, jump_col = check_row + dr, check_col + dc
                            if 0 <= jump_row < 8 and 0 <= jump_col < 8:
                                if self.board[jump_row][jump_col] == Piece.EMPTY.value:
                                    # Дамка может прыгнуть на любое количество клеток после взятия
                                    # Начинаем с клетки сразу за вражеской шашкой (jump_distance = 0)
                                    for jump_distance in range(0, 8):
                                        final_row = jump_row + dr * jump_distance
                                        final_col = jump_col + dc * jump_distance
                                        if not (0 <= final_row < 8 and 0 <= final_col < 8):
                                            break
                                        if self.board[final_row][final_col] != Piece.EMPTY.value:
                                            break
                                        captures.append((row, col, final_row, final_col))
                        break
                    elif self.board[check_row][check_col] != Piece.EMPTY.value:
                        # Своя шашка - прерываем поиск
                        break
            else:
                # Обычная шашка - проверяем только соседнюю клетку
                new_row, new_col = row + dr, col + dc
                if 0 <= new_row < 8 and 0 <= new_col < 8:
                    # Проверяем, есть ли вражеская шашка
                    enemy_pieces = [Piece.BLACK.value, Piece.BLACK_KING.value] if player == 1 else [Piece.WHITE.value, Piece.WHITE_KING.value]
                    if self.board[new_row][new_col] in enemy_pieces:
                        # Проверяем, свободна ли клетка за вражеской шашкой
                        jump_row, jump_col = new_row + dr, new_col + dc
                        if 0 <= jump_row < 8 and 0 <= jump_col < 8:
                            if self.board[jump_row][jump_col] == Piece.EMPTY.value:
                                captures.append((row, col, jump_row, jump_col))
        
        return moves, captures
    
    def make_move(self, from_row: int, from_col: int, to_row: int, to_col: int) -> bool:
        """Сделать ход"""
        if self.game_over:
            return False

        prev_player = self.current_player
        
        valid_moves = self.get_valid_moves(self.current_player)
        move = (from_row, from_col, to_row, to_col)
        
        if move not in valid_moves:
            return False
        
        # Перемещаем шашку
        piece = self.board[from_row][from_col]
        self.board[from_row][from_col] = Piece.EMPTY.value
        self.board[to_row][to_col] = piece
        
        # Проверка на взятие (делаем ДО превращения, чтобы правильно определить тип шашки)
        # Для обычной шашки взятие - это ход на 2 клетки
        # Для дамки взятие - это ход через вражескую шашку
        is_king = piece in [Piece.WHITE_KING.value, Piece.BLACK_KING.value]
        was_capture = False
        
        if abs(to_row - from_row) == 2 and abs(to_col - from_col) == 2 and not is_king:
            # Обычная шашка - взятие на 2 клетки
            was_capture = True
            captured_row = (from_row + to_row) // 2
            captured_col = (from_col + to_col) // 2
            self.board[captured_row][captured_col] = Piece.EMPTY.value
        elif is_king:
            # Дамка - проверяем, есть ли вражеская шашка на пути
            dr = 1 if to_row > from_row else -1 if to_row < from_row else 0
            dc = 1 if to_col > from_col else -1 if to_col < from_col else 0
            
            if dr != 0 and dc != 0:
                enemy_pieces = [Piece.BLACK.value, Piece.BLACK_KING.value] if self.current_player == 1 else [Piece.WHITE.value, Piece.WHITE_KING.value]
                found_enemy = False
                captured_row, captured_col = -1, -1
                
                for distance in range(1, abs(to_row - from_row)):
                    check_row = from_row + dr * distance
                    check_col = from_col + dc * distance
                    if self.board[check_row][check_col] in enemy_pieces:
                        if found_enemy:
                            # Уже была найдена вражеская шашка - это невалидный ход
                            return False
                        found_enemy = True
                        captured_row, captured_col = check_row, check_col
                    elif self.board[check_row][check_col] != Piece.EMPTY.value:
                        # Своя шашка на пути - невалидный ход
                        return False
                
                if found_enemy:
                    was_capture = True
                    self.board[captured_row][captured_col] = Piece.EMPTY.value
        
        # Проверка на превращение в дамку (после взятия, чтобы правильно обработать превращение при взятии)
        # Белые превращаются в дамку на строке 7 (внизу), черные на строке 0 (вверху)
        promoted_this_move = False
        if self.current_player == 1 and to_row == 7 and piece == Piece.WHITE.value:
            self.board[to_row][to_col] = Piece.WHITE_KING.value
            piece = Piece.WHITE_KING.value  # Обновляем переменную для дальнейших проверок
            promoted_this_move = True
        elif self.current_player == -1 and to_row == 0 and piece == Piece.BLACK.value:
            self.board[to_row][to_col] = Piece.BLACK_KING.value
            piece = Piece.BLACK_KING.value  # Обновляем переменную для дальнейших проверок
            promoted_this_move = True
        
        # Проверка окончания игры
        self._check_game_over()
        if self.game_over:
            return True
        
        # Смена игрока
        # Если это было взятие, проверяем, есть ли еще взятия для этой шашки
        if was_capture:
            # Правило проекта: если шашка стала дамкой в этом ходе — ход завершается,
            # даже если дамка могла бы продолжить бить.
            if promoted_this_move:
                self.current_player *= -1
            else:
                # Проверяем, есть ли еще взятия для шашки на новой позиции
                if not self._has_captures(to_row, to_col, self.current_player):
                    # Нет больше взятий - переходим к другому игроку
                    self.current_player *= -1
                # Если есть еще взятия, ход остается у того же игрока
        else:
            # Обычный ход - всегда переходим к другому игроку
            self.current_player *= -1

        # Обновляем правило ничьи "15 ходов на взятие последней фигуры"
        self._update_draw_rule(prev_player)
        
        return True

    def _count_player_pieces(self, player: int) -> int:
        """Посчитать количество фигур игрока (шашки + дамки)."""
        if player == 1:
            pieces = (self.board == Piece.WHITE.value) | (self.board == Piece.WHITE_KING.value)
        else:
            pieces = (self.board == Piece.BLACK.value) | (self.board == Piece.BLACK_KING.value)
        return int(np.count_nonzero(pieces))

    def _update_draw_rule(self, prev_player: int) -> None:
        """
        Реализует правило:
        - если у одной стороны осталась 1 фигура → у соперника 15 своих ходов на её взятие
        - если у обеих сторон по 1 фигуре → 30 полуходов (15 ходов на сторону), иначе ничья

        prev_player: игрок, который начинал текущий ход (важно для корректного decrement при многоходовых взятиях).
        """
        if self.game_over:
            return

        # Определяем текущую ситуацию по количеству фигур
        white_cnt = self._count_player_pieces(1)
        black_cnt = self._count_player_pieces(-1)

        new_target = None
        new_hunter = None
        new_moves_left = None

        if white_cnt == 1 and black_cnt == 1:
            new_target = 0
            new_hunter = 0
            new_moves_left = 30
        elif white_cnt == 1 and black_cnt > 0:
            new_target = 1
            new_hunter = -1
            new_moves_left = 15
        elif black_cnt == 1 and white_cnt > 0:
            new_target = -1
            new_hunter = 1
            new_moves_left = 15
        else:
            # Условие ничьи неактуально → сбрасываем
            self._draw_target_player = None
            self._draw_hunter_player = None
            self._draw_moves_left = None
            return

        activated_now = (
            self._draw_target_player != new_target
            or self._draw_hunter_player != new_hunter
            or self._draw_moves_left is None
        )
        if activated_now:
            self._draw_target_player = new_target
            self._draw_hunter_player = new_hunter
            self._draw_moves_left = new_moves_left

        # Декрементуем только на завершённом ходе (при многоходовом взятии ход не завершён)
        turn_finished = self.current_player != prev_player
        if not turn_finished:
            return

        # В ход, когда правило только активировалось (обычно после взятия до "1 фигуры"),
        # счётчик не уменьшаем — 15 ходов начинается с последующих ходов охотника.
        if activated_now:
            return

        if self._draw_target_player == 0:
            # По одной фигуре у обоих — считаем любой завершённый ход (полуход)
            self._draw_moves_left = int(self._draw_moves_left) - 1
        else:
            # Считаем только ходы охотника
            if prev_player == self._draw_hunter_player:
                self._draw_moves_left = int(self._draw_moves_left) - 1

        if self._draw_moves_left is not None and self._draw_moves_left <= 0:
            self.game_over = True
            self.winner = None  # ничья
    
    def _has_captures(self, row: int, col: int, player: int) -> bool:
        """Проверка, есть ли еще взятия для шашки"""
        _, captures = self._get_moves_for_piece(row, col, player)
        return len(captures) > 0
    
    def _check_game_over(self):
        """Проверка окончания игры"""
        white_moves = self.get_valid_moves(1)
        black_moves = self.get_valid_moves(-1)
        
        if not white_moves:
            self.game_over = True
            self.winner = -1
        elif not black_moves:
            self.game_over = True
            self.winner = 1
    
    def get_state(self) -> np.ndarray:
        """Получить состояние доски в виде вектора для модели"""
        state = np.zeros((8, 8, 5), dtype=float)
        for row in range(8):
            for col in range(8):
                piece = self.board[row][col]
                if piece > 0:
                    state[row][col][piece - 1] = 1.0
        return state.flatten()
    
    def copy(self):
        """Создать копию игры"""
        new_game = CheckersGame()
        new_game.board = self.board.copy()
        new_game.current_player = self.current_player
        new_game.game_over = self.game_over
        new_game.winner = self.winner
        return new_game

