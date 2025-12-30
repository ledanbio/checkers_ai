"""
Главное окно приложения для обучения и игры в шашки
"""
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import random
import os
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
from checkers_game import CheckersGame, Piece
from model import CheckersAI

from app.model_manager import ModelManager


class CheckersGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Шашки с ИИ - Обучение и игра")
        
        # Получаем размеры экрана для относительных размеров
        screen_width = root.winfo_screenwidth()
        screen_height = root.winfo_screenheight()
        
        # Относительные размеры (80% от экрана)
        window_width = int(screen_width * 0.8)
        window_height = int(screen_height * 0.8)
        
        # Центрируем окно
        x = (screen_width - window_width) // 2
        y = (screen_height - window_height) // 2
        
        self.root.geometry(f"{window_width}x{window_height}+{x}+{y}")
        self.root.configure(bg="#2C3E50")
        
        # Сохраняем размеры экрана для относительных вычислений
        self.screen_width = screen_width
        self.screen_height = screen_height
        
        # Переменная для полноэкранного режима
        self.fullscreen = False

        # Единая точка для поиска/удаления моделей (последняя сохранённая модель должна
        # подхватываться автоматически после обучения).
        self.model_manager = ModelManager.from_project_root()
        
        self.game = None
        # Инициализируем AI с правильной загрузкой модели
        self.initialize_ai()
        self.selected_piece = None
        self.possible_moves = []  # Список возможных ходов для выбранной шашки
        
        # Относительный размер доски (60% от минимальной стороны экрана)
        min_side = min(screen_width, screen_height)
        self.canvas_size = int(min_side * 0.6)
        self.canvas_size = (self.canvas_size // 8) * 8  # Округляем до кратного 8
        self.cell_size = self.canvas_size // 8
        
        # Привязка клавиш
        self.root.bind("<F11>", self.toggle_fullscreen)
        self.root.bind("<Escape>", lambda e: self.exit_fullscreen() if self.fullscreen else None)
        
        # Инициализация данных для графиков
        self.training_epochs = []
        self.training_accuracies = []
        self.training_losses = []
        
        self.setup_main_window()
        self.update_accuracy_display()
    
    def initialize_ai(self):
        """Инициализировать AI с правильной загрузкой модели"""
        try:
            latest = self.model_manager.find_latest_model()
            if latest is not None and latest.exists():
                print(f"Инициализация: используем модель: {latest}")
                self.ai = CheckersAI(str(latest))
            else:
                self.ai = CheckersAI()
        except Exception as e:
            print(f"Ошибка инициализации AI: {e}")
            self.ai = CheckersAI()
    
    def toggle_fullscreen(self, event=None):
        """Переключить полноэкранный режим"""
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)
        if self.fullscreen:
            self.root.config(cursor="none")  # Скрыть курсор в полноэкранном режиме
        else:
            self.root.config(cursor="")
    
    def exit_fullscreen(self):
        """Выйти из полноэкранного режима"""
        self.fullscreen = False
        self.root.attributes("-fullscreen", False)
        self.root.config(cursor="")
    
    def setup_main_window(self):
        """Настройка главного окна с улучшенным дизайном"""
        # Главный контейнер с отступами
        main_container = tk.Frame(self.root, bg="#2C3E50")
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Заголовок с улучшенным дизайном
        header_frame = tk.Frame(main_container, bg="#34495E", relief=tk.RAISED, bd=3)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = tk.Label(
            header_frame, 
            text="♟️ Шашки с ИИ", 
            font=("Arial", 32, "bold"),
            bg="#34495E",
            fg="#ECF0F1"
        )
        title_label.pack(pady=15)
        
        subtitle_label = tk.Label(
            header_frame,
            text="Обучение нейронной сети и игра",
            font=("Arial", 14),
            bg="#34495E",
            fg="#BDC3C7"
        )
        subtitle_label.pack(pady=(0, 15))
        
        # Отображение точности модели с улучшенным дизайном
        accuracy_container = tk.Frame(main_container, bg="#34495E", relief=tk.RAISED, bd=2)
        accuracy_container.pack(fill=tk.X, pady=(0, 20))
        
        accuracy_inner = tk.Frame(accuracy_container, bg="#34495E")
        accuracy_inner.pack(pady=15)
        
        accuracy_label = tk.Label(
            accuracy_inner,
            text="Текущая точность модели:",
            font=("Arial", 16),
            bg="#34495E",
            fg="#ECF0F1"
        )
        accuracy_label.pack(side=tk.LEFT, padx=15)
        
        self.accuracy_value = tk.Label(
            accuracy_inner,
            text="0.00%",
            font=("Arial", 20, "bold"),
            bg="#27AE60",
            fg="white",
            relief=tk.RAISED,
            bd=3,
            padx=20,
            pady=5
        )
        self.accuracy_value.pack(side=tk.LEFT, padx=15)
        
        # Кнопки выбора режима с улучшенным дизайном
        button_frame = tk.Frame(main_container, bg="#2C3E50")
        button_frame.pack(pady=20, fill=tk.BOTH, expand=True)
        
        # Стиль для кнопок
        button_style = {
            "font": ("Arial", 18, "bold"),
            "width": 25,
            "height": 2,
            "relief": tk.RAISED,
            "bd": 4,
            "cursor": "hand2"
        }
        
        play_button = tk.Button(
            button_frame,
            text="🎮 Играть с моделью",
            command=self.start_game_window,
            bg="#27AE60",
            fg="white",
            activebackground="#229954",
            activeforeground="white",
            **button_style
        )
        play_button.pack(pady=15, fill=tk.X, padx=50)
        
        train_button = tk.Button(
            button_frame,
            text="🧠 Обучить модель",
            command=self.start_training_window,
            bg="#3498DB",
            fg="white",
            activebackground="#2980B9",
            activeforeground="white",
            **button_style
        )
        train_button.pack(pady=15, fill=tk.X, padx=50)
        
        refresh_button = tk.Button(
            button_frame,
            text="🔄 Обновить точность",
            command=self.update_accuracy_display,
            bg="#E67E22",
            fg="white",
            activebackground="#D35400",
            activeforeground="white",
            font=("Arial", 14, "bold"),
            width=25,
            height=1,
            relief=tk.RAISED,
            bd=3,
            cursor="hand2"
        )
        refresh_button.pack(pady=15, fill=tk.X, padx=50)
        
        # Кнопка полноэкранного режима
        fullscreen_button = tk.Button(
            button_frame,
            text="⛶ Полноэкранный режим (F11)",
            command=self.toggle_fullscreen,
            bg="#7F8C8D",
            fg="white",
            activebackground="#5D6D7E",
            activeforeground="white",
            font=("Arial", 12),
            width=25,
            height=1,
            relief=tk.RAISED,
            bd=2,
            cursor="hand2"
        )
        fullscreen_button.pack(pady=10, fill=tk.X, padx=50)
        
        # Подсказка внизу
        hint_label = tk.Label(
            main_container,
            text="💡 Подсказка: Нажмите F11 для полноэкранного режима, Esc для выхода",
            font=("Arial", 10),
            bg="#2C3E50",
            fg="#95A5A6"
        )
        hint_label.pack(pady=(10, 0))
    
    def update_graphs(self):
        """Обновить графики обучения"""
        if not hasattr(self, 'canvas_plot') or not hasattr(self, 'training_epochs') or len(self.training_epochs) == 0:
            return
        
        try:
            # Очищаем предыдущие графики
            self.ax1.clear()
            self.ax2.clear()
            
            # График точности
            if len(self.training_accuracies) > 0:
                self.ax1.plot(self.training_epochs, self.training_accuracies, 'o-', color='#27AE60', linewidth=2, markersize=6)
                self.ax1.set_title('Игровая сила модели', color='#ECF0F1', fontsize=12)
                self.ax1.set_xlabel('Эпоха', color='#ECF0F1')
                self.ax1.set_ylabel('Игровая сила (%)', color='#ECF0F1')
                self.ax1.grid(True, alpha=0.3, color='#7F8C8D')
                self.ax1.set_facecolor('#2C3E50')
                self.ax1.tick_params(colors='#ECF0F1')
                self.ax1.spines['bottom'].set_color('#ECF0F1')
                self.ax1.spines['top'].set_color('#ECF0F1')
                self.ax1.spines['right'].set_color('#ECF0F1')
                self.ax1.spines['left'].set_color('#ECF0F1')
            
            # График потерь
            if len(self.training_losses) > 0:
                self.ax2.plot(self.training_epochs, self.training_losses, 'o-', color='#E74C3C', linewidth=2, markersize=6)
                self.ax2.set_title('Потеря (Loss)', color='#ECF0F1', fontsize=12)
                self.ax2.set_xlabel('Эпоха', color='#ECF0F1')
                self.ax2.set_ylabel('Потеря', color='#ECF0F1')
                self.ax2.grid(True, alpha=0.3, color='#7F8C8D')
                self.ax2.set_facecolor('#2C3E50')
                self.ax2.tick_params(colors='#ECF0F1')
                self.ax2.spines['bottom'].set_color('#ECF0F1')
                self.ax2.spines['top'].set_color('#ECF0F1')
                self.ax2.spines['right'].set_color('#ECF0F1')
                self.ax2.spines['left'].set_color('#ECF0F1')
            
            plt.tight_layout()
            self.canvas_plot.draw()
        except Exception as e:
            print(f"Ошибка обновления графиков: {e}")
    
    def save_logs(self, log_filename):
        """Сохранить логи в файл"""
        try:
            if hasattr(self, 'log_text'):
                log_content = self.log_text.get(1.0, tk.END)
                with open(log_filename, 'w', encoding='utf-8') as f:
                    f.write(log_content)
                messagebox.showinfo("Успех", f"Логи сохранены в:\n{log_filename}")
            else:
                messagebox.showerror("Ошибка", "Логи не доступны для сохранения")
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить логи: {e}")
    
    def save_graphs_to_pdf(self, output_dir="training_logs"):
        """Сохранить графики обучения в PDF на белом фоне"""
        try:
            if not hasattr(self, 'training_epochs') or len(self.training_epochs) == 0:
                messagebox.showwarning("Предупреждение", "Нет данных для сохранения графиков.\nСначала запустите обучение.")
                return
            
            # Создаем директорию, если не существует
            os.makedirs(output_dir, exist_ok=True)
            
            # Создаем имя файла с временной меткой
            pdf_filename = os.path.join(output_dir, f"training_graphs_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")
            
            # Создаем PDF файл
            with PdfPages(pdf_filename) as pdf:
                # Создаем фигуру для PDF (белый фон)
                fig_pdf, (ax1_pdf, ax2_pdf) = plt.subplots(2, 1, figsize=(10, 8))
                fig_pdf.patch.set_facecolor('white')
                ax1_pdf.set_facecolor('white')
                ax2_pdf.set_facecolor('white')
                
                # График точности на белом фоне
                ax1_pdf.plot(
                    self.training_epochs,
                    self.training_accuracies,
                    'o-',
                    color='#27AE60',
                    linewidth=2.5,
                    markersize=8,
                    markerfacecolor='#27AE60',
                    markeredgecolor='#229954',
                    markeredgewidth=1.5
                )
                ax1_pdf.set_title('Игровая сила модели', fontsize=16, fontweight='bold', color='#2C3E50', pad=15)
                ax1_pdf.set_xlabel('Эпоха', fontsize=12, color='#2C3E50', fontweight='bold')
                ax1_pdf.set_ylabel('Игровая сила (%)', fontsize=12, color='#2C3E50', fontweight='bold')
                ax1_pdf.grid(True, alpha=0.3, color='#7F8C8D', linestyle='--', linewidth=0.8)
                ax1_pdf.set_facecolor('white')
                ax1_pdf.tick_params(colors='#2C3E50', labelsize=10)
                ax1_pdf.spines['bottom'].set_color('#34495E')
                ax1_pdf.spines['top'].set_color('#34495E')
                ax1_pdf.spines['right'].set_color('#34495E')
                ax1_pdf.spines['left'].set_color('#34495E')
                
                # Добавляем аннотацию с максимальной точностью
                if len(self.training_accuracies) > 0:
                    max_acc = max(self.training_accuracies)
                    max_epoch = self.training_epochs[self.training_accuracies.index(max_acc)]
                    ax1_pdf.annotate(
                        f'Макс: {max_acc:.2f}%',
                        xy=(max_epoch, max_acc),
                        xytext=(10, 10),
                        textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='#27AE60', alpha=0.7),
                        fontsize=10,
                        color='white',
                        fontweight='bold'
                    )
                
                # График потерь на белом фоне
                ax2_pdf.plot(
                    self.training_epochs,
                    self.training_losses,
                    'o-',
                    color='#E74C3C',
                    linewidth=2.5,
                    markersize=8,
                    markerfacecolor='#E74C3C',
                    markeredgecolor='#C0392B',
                    markeredgewidth=1.5
                )
                ax2_pdf.set_title('Потеря (Loss)', fontsize=16, fontweight='bold', color='#2C3E50', pad=15)
                ax2_pdf.set_xlabel('Эпоха', fontsize=12, color='#2C3E50', fontweight='bold')
                ax2_pdf.set_ylabel('Потеря', fontsize=12, color='#2C3E50', fontweight='bold')
                ax2_pdf.grid(True, alpha=0.3, color='#7F8C8D', linestyle='--', linewidth=0.8)
                ax2_pdf.set_facecolor('white')
                ax2_pdf.tick_params(colors='#2C3E50', labelsize=10)
                ax2_pdf.spines['bottom'].set_color('#34495E')
                ax2_pdf.spines['top'].set_color('#34495E')
                ax2_pdf.spines['right'].set_color('#34495E')
                ax2_pdf.spines['left'].set_color('#34495E')
                
                # Добавляем аннотацию с минимальной потерей
                if len(self.training_losses) > 0:
                    min_loss = min(self.training_losses)
                    min_epoch = self.training_epochs[self.training_losses.index(min_loss)]
                    ax2_pdf.annotate(
                        f'Мин: {min_loss:.4f}',
                        xy=(min_epoch, min_loss),
                        xytext=(10, 10),
                        textcoords='offset points',
                        bbox=dict(boxstyle='round,pad=0.5', facecolor='#E74C3C', alpha=0.7),
                        fontsize=10,
                        color='white',
                        fontweight='bold'
                    )
                
                plt.tight_layout(pad=3.0)
                
                # Сохраняем в PDF
                pdf.savefig(fig_pdf, bbox_inches='tight', facecolor='white', edgecolor='none')
                plt.close(fig_pdf)
            
            messagebox.showinfo("Успех", f"Графики сохранены в PDF:\n{pdf_filename}")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сохранить графики в PDF: {e}")
            print(f"Ошибка сохранения графиков: {e}")

    def reset_training(self):
        """Сбросить данные обучения модели"""
        # Подтверждение действия
        response = messagebox.askyesno(
            "Подтверждение",
            "Вы уверены, что хотите удалить обученную модель?\nЭто действие нельзя отменить.",
            icon='warning'
        )
        
        if not response:
            return
        
        try:
            deleted_files = self.model_manager.delete_all_models()
            
            # Создаем новый экземпляр AI
            self.ai = CheckersAI()
            
            # Сбрасываем данные обучения
            self.training_epochs = []
            self.training_accuracies = []
            self.training_losses = []

            # Очищаем графики
            if hasattr(self, 'canvas_plot'):
                self.ax1.clear()
                self.ax2.clear()
                self.canvas_plot.draw()

            if hasattr(self, 'progress_label'):
                self.progress_label.config(text="⏳ Обучение сброшено")
            
            # Обновляем отображение точности
            self.update_accuracy_display()

            messagebox.showinfo("Сброс", f"Удалено {deleted_files} файлов модели.\nМодель сброшена до начального состояния.")
            
        except Exception as e:
            messagebox.showerror("Ошибка", f"Не удалось сбросить обучение: {e}")
    
    def update_accuracy_display(self):
        """Обновить отображение точности"""
        try:
            # Обновляем точность из текущей модели
            accuracy = self.ai.get_accuracy()
            self.accuracy_value.config(text=f"{accuracy:.2f}%")
        except Exception as e:
            print(f"Ошибка при обновлении отображения точности: {e}")
            self.accuracy_value.config(text="0.00%")
    
    def start_game_window(self):
        """Запустить окно игры с улучшенным интерфейсом"""
        game_window = tk.Toplevel(self.root)
        game_window.title("Игра в шашки")
        
        # Сразу открываем в полноэкранном режиме
        game_window.attributes("-fullscreen", True)
        game_window.configure(bg="#2C3E50")
        
        # Привязка клавиш для полноэкранного режима
        game_window.bind("<F11>", lambda e: self.toggle_fullscreen_game(game_window))
        game_window.bind("<Escape>", lambda e: self.exit_fullscreen_game(game_window))
        
        self.game = CheckersGame()
        self.game_window = game_window
        self.game_fullscreen = True  # Устанавливаем флаг, что уже в полноэкранном режиме
        
        # Главный контейнер
        main_container = tk.Frame(game_window, bg="#2C3E50")
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=15)
        
        # Информационная панель с улучшенным дизайном
        info_frame = tk.Frame(main_container, bg="#34495E", relief=tk.RAISED, bd=3)
        info_frame.pack(fill=tk.X, pady=(0, 15))
        
        self.current_player_label = tk.Label(
            info_frame,
            text="Ход: Белые (Вы)",
            font=("Arial", 18, "bold"),
            bg="#34495E",
            fg="#ECF0F1",
            pady=12
        )
        self.current_player_label.pack()
        
        # Контейнер для доски с рамкой
        board_container = tk.Frame(main_container, bg="#34495E", relief=tk.RAISED, bd=5)
        board_container.pack(pady=10)
        
        # Адаптируем размер доски для полноэкранного режима сразу
        game_window.update()
        screen_width = game_window.winfo_screenwidth()
        screen_height = game_window.winfo_screenheight()
        max_size = int(min(screen_width, screen_height) * 0.85)
        self.canvas_size = (max_size // 8) * 8
        self.cell_size = self.canvas_size // 8
        
        # Холст для доски
        self.canvas = tk.Canvas(
            board_container,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="#DEB887",
            highlightthickness=3,
            highlightbackground="#2C3E50"
        )
        self.canvas.pack(padx=5, pady=5)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        
        # Панель управления
        control_frame = tk.Frame(main_container, bg="#2C3E50")
        control_frame.pack(pady=15, fill=tk.X)
        
        new_game_button = tk.Button(
            control_frame,
            text="🔄 Новая игра",
            font=("Arial", 14, "bold"),
            command=lambda: self.reset_game(game_window),
            bg="#E74C3C",
            fg="white",
            activebackground="#C0392B",
            activeforeground="white",
            relief=tk.RAISED,
            bd=3,
            padx=20,
            pady=8,
            cursor="hand2"
        )
        new_game_button.pack(side=tk.LEFT, padx=10)
        
        fullscreen_game_button = tk.Button(
            control_frame,
            text="⛶ Полноэкранный (F11)",
            font=("Arial", 12),
            command=lambda: self.toggle_fullscreen_game(game_window),
            bg="#7F8C8D",
            fg="white",
            activebackground="#5D6D7E",
            activeforeground="white",
            relief=tk.RAISED,
            bd=2,
            padx=15,
            pady=6,
            cursor="hand2"
        )
        fullscreen_game_button.pack(side=tk.LEFT, padx=10)
        
        close_button = tk.Button(
            control_frame,
            text="✖ Закрыть",
            font=("Arial", 12),
            command=game_window.destroy,
            bg="#95A5A6",
            fg="white",
            activebackground="#7F8C8D",
            activeforeground="white",
            relief=tk.RAISED,
            bd=2,
            padx=15,
            pady=6,
            cursor="hand2"
        )
        close_button.pack(side=tk.RIGHT, padx=10)
        
        self.draw_board()
    
    def toggle_fullscreen_game(self, window):
        """Переключить полноэкранный режим для окна игры"""
        self.game_fullscreen = not self.game_fullscreen
        window.attributes("-fullscreen", self.game_fullscreen)
        if self.game_fullscreen:
            # Адаптируем размер доски для полноэкранного режима
            window.update()
            screen_width = window.winfo_screenwidth()
            screen_height = window.winfo_screenheight()
            # Увеличиваем доску для полноэкранного режима (85% от минимальной стороны)
            max_size = int(min(screen_width, screen_height) * 0.85)
            self.canvas_size = (max_size // 8) * 8
            self.cell_size = self.canvas_size // 8
            if hasattr(self, 'canvas'):
                self.canvas.config(width=self.canvas_size, height=self.canvas_size)
                self.draw_board()
        else:
            # Возвращаем относительный размер
            min_side = min(self.screen_width, self.screen_height)
            self.canvas_size = int(min_side * 0.6)
            self.canvas_size = (self.canvas_size // 8) * 8
            self.cell_size = self.canvas_size // 8
            if hasattr(self, 'canvas'):
                self.canvas.config(width=self.canvas_size, height=self.canvas_size)
                self.draw_board()
    
    def exit_fullscreen_game(self, window):
        """Выйти из полноэкранного режима для окна игры"""
        if self.game_fullscreen:
            self.toggle_fullscreen_game(window)
    
    def start_training_window(self):
        """Запустить окно обучения с улучшенным интерфейсом"""
        train_window = tk.Toplevel(self.root)
        train_window.title("Обучение модели")
        
        # Увеличенное окно обучения (70% от экрана)
        window_width = int(self.screen_width * 0.7)
        window_height = int(self.screen_height * 0.85)
        x = (self.screen_width - window_width) // 2
        y = (self.screen_height - window_height) // 2
        train_window.geometry(f"{window_width}x{window_height}+{x}+{y}")
        train_window.configure(bg="#2C3E50")
        
        # Создаем директорию для логов
        log_dir = "training_logs"
        os.makedirs(log_dir, exist_ok=True)
        log_filename = os.path.join(log_dir, f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        
        # Главный контейнер
        main_container = tk.Frame(train_window, bg="#2C3E50")
        main_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # Заголовок
        header_frame = tk.Frame(main_container, bg="#34495E", relief=tk.RAISED, bd=3)
        header_frame.pack(fill=tk.X, pady=(0, 20))
        
        title_label = tk.Label(
            header_frame,
            text="🧠 Обучение модели",
            font=("Arial", 24, "bold"),
            bg="#34495E",
            fg="#ECF0F1",
            pady=15
        )
        title_label.pack()
        
        # Параметры обучения с улучшенным дизайном
        params_frame = tk.Frame(main_container, bg="#34495E", relief=tk.RAISED, bd=2)
        params_frame.pack(fill=tk.X, pady=15)
        
        params_inner = tk.Frame(params_frame, bg="#34495E")
        params_inner.pack(pady=20, padx=20)
        
        tk.Label(
            params_inner,
            text="Количество эпох:",
            font=("Arial", 14),
            bg="#34495E",
            fg="#ECF0F1"
        ).grid(row=0, column=0, padx=15, pady=12, sticky="e")
        
        epochs_var = tk.StringVar(value="20")
        epochs_entry = tk.Entry(
            params_inner,
            textvariable=epochs_var,
            font=("Arial", 14),
            width=12,
            relief=tk.RAISED,
            bd=2
        )
        epochs_entry.grid(row=0, column=1, padx=15, pady=12)
        
        tk.Label(
            params_inner,
            text="Игр на эпоху:",
            font=("Arial", 14),
            bg="#34495E",
            fg="#ECF0F1"
        ).grid(row=1, column=0, padx=15, pady=12, sticky="e")
        
        games_var = tk.StringVar(value="50")
        games_entry = tk.Entry(
            params_inner,
            textvariable=games_var,
            font=("Arial", 14),
            width=12,
            relief=tk.RAISED,
            bd=2
        )
        games_entry.grid(row=1, column=1, padx=15, pady=12)
        
        # Выбор типа обучения
        tk.Label(
            params_inner,
            text="Тип обучения:",
            font=("Arial", 14),
            bg="#34495E",
            fg="#ECF0F1"
        ).grid(row=2, column=0, padx=15, pady=12, sticky="ne")
        
        training_type_var = tk.StringVar(value="classic")
        training_type_frame = tk.Frame(params_inner, bg="#34495E")
        training_type_frame.grid(row=2, column=1, padx=15, pady=12, sticky="w")
        
        # Классическое обучение
        classic_frame = tk.Frame(training_type_frame, bg="#34495E")
        classic_frame.pack(fill=tk.X, pady=5)
        
        classic_radio = tk.Radiobutton(
            classic_frame,
            text="Классическое обучение",
            variable=training_type_var,
            value="classic",
            font=("Arial", 12, "bold"),
            bg="#34495E",
            fg="#ECF0F1",
            activebackground="#34495E",
            activeforeground="#ECF0F1",
            selectcolor="#2C3E50",
            anchor="w"
        )
        classic_radio.pack(anchor="w")
        
        classic_desc = tk.Label(
            classic_frame,
            text="  • Обучение на результатах игр\n  • Быстрое обучение\n  • Подходит для начального этапа",
            font=("Arial", 10),
            bg="#34495E",
            fg="#BDC3C7",
            justify=tk.LEFT,
            anchor="w"
        )
        classic_desc.pack(anchor="w", padx=(25, 0))
        
        # DQN обучение
        dqn_frame = tk.Frame(training_type_frame, bg="#34495E")
        dqn_frame.pack(fill=tk.X, pady=5)
        
        dqn_radio = tk.Radiobutton(
            dqn_frame,
            text="DQN (Deep Q-Learning)",
            variable=training_type_var,
            value="dqn",
            font=("Arial", 12, "bold"),
            bg="#34495E",
            fg="#ECF0F1",
            activebackground="#34495E",
            activeforeground="#ECF0F1",
            selectcolor="#2C3E50",
            anchor="w"
        )
        dqn_radio.pack(anchor="w")
        
        dqn_desc = tk.Label(
            dqn_frame,
            text="  • Обучение с experience replay\n  • Более стабильное обучение\n  • Система наград за ходы",
            font=("Arial", 10),
            bg="#34495E",
            fg="#BDC3C7",
            justify=tk.LEFT,
            anchor="w"
        )
        dqn_desc.pack(anchor="w", padx=(25, 0))
        
        # Чекбокс для self-play с улучшенным дизайном
        self_play_var = tk.BooleanVar(value=False)
        self_play_check = tk.Checkbutton(
            params_inner,
            text="🎯 Использовать self-play (модель играет против себя)",
            variable=self_play_var,
            font=("Arial", 12),
            bg="#34495E",
            fg="#ECF0F1",
            activebackground="#34495E",
            activeforeground="#ECF0F1",
            selectcolor="#2C3E50"
        )
        self_play_check.grid(row=3, column=0, columnspan=2, padx=15, pady=15, sticky="w")
        
        # Прогресс бар с улучшенным дизайном
        progress_frame = tk.Frame(main_container, bg="#34495E", relief=tk.RAISED, bd=2)
        progress_frame.pack(fill=tk.X, pady=15)
        
        progress_inner = tk.Frame(progress_frame, bg="#34495E")
        progress_inner.pack(pady=20, padx=20)
        
        self.progress_label = tk.Label(
            progress_inner,
            text="⏳ Готов к обучению",
            font=("Arial", 14, "bold"),
            bg="#34495E",
            fg="#ECF0F1"
        )
        self.progress_label.pack(pady=(0, 10))
        
        self.progress_bar = ttk.Progressbar(
            progress_inner,
            length=500,
            mode='determinate',
            style="TProgressbar"
        )
        self.progress_bar.pack(pady=10)
        
        # Настройка стиля прогресс-бара
        style = ttk.Style()
        style.theme_use('default')
        style.configure("TProgressbar",
                       background='#27AE60',
                       troughcolor='#34495E',
                       borderwidth=0,
                       lightcolor='#27AE60',
                       darkcolor='#27AE60')
        
        self.accuracy_label = tk.Label(
            progress_inner,
            text="Игровая сила: -",
            font=("Arial", 16, "bold"),
            bg="#34495E",
            fg="#F39C12"
        )
        self.accuracy_label.pack(pady=10)
        
        # Создаем контейнер для графиков и логов (в две колонки)
        # Важно: ниже есть панель управления (кнопки). Поэтому content_frame должен занимать
        # только оставшееся место, не "съедая" нижние кнопки.
        content_frame = tk.Frame(main_container, bg="#2C3E50")
        content_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=15)
        # Разрешаем content_frame сжиматься, иначе большие виджеты (matplotlib/logs)
        # могут вытолкнуть нижнюю панель управления за границы окна.
        content_frame.pack_propagate(False)
        
        # Левая колонка - графики
        left_frame = tk.Frame(content_frame, bg="#34495E", relief=tk.RAISED, bd=2)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        left_frame.pack_propagate(False)
        
        graph_label = tk.Label(
            left_frame,
            text="📊 Графики обучения",
            font=("Arial", 14, "bold"),
            bg="#34495E",
            fg="#ECF0F1",
            pady=10
        )
        graph_label.pack()
        
        # Создаем фигуру для графиков
        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(6, 5))
        self.fig.patch.set_facecolor('#34495E')
        self.ax1.set_facecolor('#2C3E50')
        self.ax2.set_facecolor('#2C3E50')
        
        # Настройка цветов для графиков
        for ax in [self.ax1, self.ax2]:
            ax.tick_params(colors='#ECF0F1')
            ax.spines['bottom'].set_color('#ECF0F1')
            ax.spines['top'].set_color('#ECF0F1')
            ax.spines['right'].set_color('#ECF0F1')
            ax.spines['left'].set_color('#ECF0F1')
            ax.xaxis.label.set_color('#ECF0F1')
            ax.yaxis.label.set_color('#ECF0F1')
            ax.title.set_color('#ECF0F1')
        
        self.ax1.set_title('Игровая сила модели', color='#ECF0F1', fontsize=12)
        self.ax1.set_xlabel('Эпоха', color='#ECF0F1')
        self.ax1.set_ylabel('Игровая сила (%)', color='#ECF0F1')
        self.ax1.grid(True, alpha=0.3, color='#7F8C8D')
        
        self.ax2.set_title('Потеря (Loss)', color='#ECF0F1', fontsize=12)
        self.ax2.set_xlabel('Эпоха', color='#ECF0F1')
        self.ax2.set_ylabel('Потеря', color='#ECF0F1')
        self.ax2.grid(True, alpha=0.3, color='#7F8C8D')
        
        plt.tight_layout()
        
        # Встраиваем график в tkinter
        self.canvas_plot = FigureCanvasTkAgg(self.fig, left_frame)
        self.canvas_plot.get_tk_widget().pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Правая колонка - логи
        right_frame = tk.Frame(content_frame, bg="#34495E", relief=tk.RAISED, bd=2)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        right_frame.pack_propagate(False)

        # Внутри right_frame используем grid, чтобы нижняя панель кнопок
        # всегда оставалась видимой (ScrolledText не должен "съедать" её).
        right_frame.grid_columnconfigure(0, weight=1)
        right_frame.grid_rowconfigure(1, weight=1)  # row=1 — поле логов
        
        log_label = tk.Label(
            right_frame,
            text="📝 Логи обучения",
            font=("Arial", 14, "bold"),
            bg="#34495E",
            fg="#ECF0F1",
            pady=10
        )
        log_label.grid(row=0, column=0, sticky="ew")
        
        # Текстовое поле для логов
        self.log_text = scrolledtext.ScrolledText(
            right_frame,
            wrap=tk.WORD,
            font=("Courier", 10),
            bg="#2C3E50",
            fg="#ECF0F1",
            insertbackground="#ECF0F1",
            relief=tk.FLAT,
            bd=2
        )
        self.log_text.grid(row=1, column=0, sticky="nsew", padx=10, pady=(0, 10))
        
        # Кнопки сохранения (2 колонки, растягиваются)
        save_buttons_frame = tk.Frame(right_frame, bg="#34495E")
        save_buttons_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=(0, 10))
        save_buttons_frame.columnconfigure(0, weight=1)
        save_buttons_frame.columnconfigure(1, weight=1)
        
        save_log_button = tk.Button(
            save_buttons_frame,
            text="💾 Сохранить логи",
            font=("Arial", 11),
            command=lambda: self.save_logs(log_filename),
            bg="#3498DB",
            fg="white",
            activebackground="#2980B9",
            activeforeground="white",
            relief=tk.RAISED,
            bd=2,
            padx=10,
            pady=5,
            cursor="hand2"
        )
        save_log_button.grid(row=0, column=0, sticky="ew", padx=(0, 6), pady=4)
        
        # Кнопка сохранения графиков в PDF
        save_graphs_button = tk.Button(
            save_buttons_frame,
            text="📊 Сохранить графики (PDF)",
            font=("Arial", 11),
            command=lambda: self.save_graphs_to_pdf(log_dir),
            bg="#E67E22",
            fg="white",
            activebackground="#D35400",
            activeforeground="white",
            relief=tk.RAISED,
            bd=2,
            padx=10,
            pady=5,
            cursor="hand2"
        )
        save_graphs_button.grid(row=0, column=1, sticky="ew", padx=(6, 0), pady=4)
        
        # Панель управления обучением (одна строка: Сброс / Старт / Закрыть)
        # Закрепляем снизу, чтобы кнопки всегда были видны.
        control_frame = tk.Frame(main_container, bg="#2C3E50")
        control_frame.pack(side=tk.BOTTOM, pady=15, fill=tk.X)
        control_frame.columnconfigure(0, weight=1)
        control_frame.columnconfigure(1, weight=2)
        control_frame.columnconfigure(2, weight=1)

        reset_button = tk.Button(
            control_frame,
            text="♻️ Сбросить обучение",
            font=("Arial", 13, "bold"),
            command=self.reset_training,
            bg="#E67E22",
            fg="white",
            activebackground="#D35400",
            activeforeground="white",
            relief=tk.RAISED,
            bd=3,
            padx=18,
            pady=10,
            cursor="hand2",
        )
        reset_button.grid(row=0, column=0, sticky="ew", padx=(0, 10))
        
        # Кнопка запуска обучения
        def start_training():
            try:
                epochs = int(epochs_var.get())
                games = int(games_var.get())
                
                if epochs <= 0 or games <= 0:
                    messagebox.showerror("Ошибка", "Введите положительные числа")
                    return
                
                self.progress_bar['maximum'] = epochs
                self.progress_bar['value'] = 0
                
                training_type = training_type_var.get()
                use_self_play = self_play_var.get()

                def _ui_alive() -> bool:
                    try:
                        return bool(train_window.winfo_exists())
                    except Exception:
                        return False

                def _append_log_ui(text: str) -> None:
                    # Важно: вызывать только из UI потока через train_window.after(...)
                    if not _ui_alive():
                        return
                    if hasattr(self, "log_text") and getattr(self.log_text, "winfo_exists", lambda: 0)():
                        self.log_text.insert(tk.END, text)
                        self.log_text.see(tk.END)

                def training_callback(epoch, total_epochs, accuracy, loss):
                    """
                    Callback from trainer thread.
                    В Tkinter нельзя трогать виджеты из не-UI потока → всегда через after().
                    """
                    # Сохраняем в файл (безопасно делать в фоне)
                    loss_str = f"{loss:.4f}" if loss is not None else "N/A"
                    log_message = (
                        f"[Эпоха {epoch}/{total_epochs}] Игровая сила: {accuracy:.2f}% | Потеря: {loss_str}\n"
                    )
                    with open(log_filename, "a", encoding="utf-8") as f:
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        f.write(f"[{timestamp}] {log_message}")

                    # Обновляем данные для графиков в фоне (быстро), но рисуем графики в UI потоке
                    self.training_epochs.append(epoch)
                    self.training_accuracies.append(accuracy)
                    self.training_losses.append(loss if loss is not None else 0.0)

                    def _update_ui():
                        if not _ui_alive():
                            return
                        self.progress_bar["value"] = epoch
                        self.progress_label.config(text=f"Эпоха {epoch}/{total_epochs}")
                        self.accuracy_label.config(
                            text=f"Игровая сила: {accuracy:.2f}% | Потеря: {loss_str}"
                        )
                        self.update_graphs()
                        _append_log_ui(log_message)

                    try:
                        train_window.after(0, _update_ui)
                    except Exception:
                        # Окно могли уже закрыть/уничтожить — просто молча прекращаем UI апдейты
                        pass
                
                def train_thread():
                    # Очищаем предыдущие данные
                    self.training_epochs = []
                    self.training_accuracies = []
                    self.training_losses = []
                    try:
                        train_window.after(0, lambda: _append_log_ui(""))  # ensure widget exists
                        train_window.after(
                            0, lambda: self.log_text.delete(1.0, tk.END) if hasattr(self, "log_text") else None
                        )
                    except Exception:
                        pass
                    
                    # Начальное сообщение
                    start_message = f"Начало обучения: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                    start_message += f"Метод: {training_type}\n"
                    start_message += f"Параметры: Эпох={epochs}, Игр на эпоху={games}, Self-play={use_self_play}\n"
                    start_message += "-" * 50 + "\n"

                    try:
                        train_window.after(0, lambda: _append_log_ui(start_message))
                    except Exception:
                        pass
                    
                    with open(log_filename, 'w', encoding='utf-8') as f:
                        f.write(start_message)
                    
                    try:
                        latest_model = self.model_manager.find_latest_model()
                        latest_model_path = (
                            str(latest_model) if latest_model is not None and latest_model.exists() else None
                        )

                        if training_type == "dqn":
                            # DQN обучение
                            from dqn_trainer import DQNTrainer
                            trainer = DQNTrainer(model_path=latest_model_path) if latest_model_path else DQNTrainer()
                            opponent_type = 'model' if use_self_play else 'random'
                            accuracy = trainer.train(epochs, games, training_callback, opponent_type=opponent_type)
                        else:
                            # Классическое обучение
                            try:
                                from train import Trainer
                                trainer = Trainer(model_path=latest_model_path) if latest_model_path else Trainer()
                                accuracy = trainer.train(epochs, games, training_callback, use_self_play=use_self_play)
                            except ImportError:
                                # Если модуль train не найден, используем DQN
                                from dqn_trainer import DQNTrainer
                                trainer = DQNTrainer(model_path=latest_model_path) if latest_model_path else DQNTrainer()
                                opponent_type = 'model' if use_self_play else 'random'
                                accuracy = trainer.train(epochs, games, training_callback, opponent_type=opponent_type)
                        
                        # Финальное сообщение
                        end_message = f"\n{'='*50}\n"
                        end_message += f"Обучение завершено: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                        end_message += f"Финальная игровая сила: {accuracy:.2f}%\n"
                        end_message += f"Логи сохранены в: {log_filename}\n"
                        
                        if hasattr(self, 'log_text'):
                            self.log_text.insert(tk.END, end_message)
                            self.log_text.see(tk.END)
                        
                        with open(log_filename, 'a', encoding='utf-8') as f:
                            f.write(end_message)

                        def _finish_ui():
                            if not _ui_alive():
                                return
                            _append_log_ui(end_message)
                            self.progress_label.config(text=f"Обучение завершено! Игровая сила: {accuracy:.2f}%")
                            # Перезагружаем модель после обучения (в UI потоке)
                            self.initialize_ai()
                            self.update_accuracy_display()

                        try:
                            train_window.after(0, _finish_ui)
                        except Exception:
                            pass
                        
                        train_window.after(0, lambda: messagebox.showinfo(
                            "Успех", 
                            f"Обучение завершено!\nИгровая сила: {accuracy:.2f}%\n\nЛоги сохранены в:\n{log_filename}"
                        ))
                        
                    except Exception as e:
                        error_message = f"Ошибка при обучении: {str(e)}\n"
                        try:
                            train_window.after(0, lambda: _append_log_ui(error_message))
                        except Exception:
                            pass
                        
                        with open(log_filename, 'a', encoding='utf-8') as f:
                            f.write(error_message)
                        
                        train_window.after(0, lambda: messagebox.showerror(
                            "Ошибка", 
                            f"Произошла ошибка при обучении:\n{str(e)}"
                        ))
                
                thread = threading.Thread(target=train_thread, daemon=True)
                self._training_thread = thread
                thread.start()
                
            except ValueError:
                messagebox.showerror("Ошибка", "Введите корректные числа")
        
        train_button = tk.Button(
            control_frame,
            text="🚀 Начать обучение",
            font=("Arial", 14, "bold"),
            command=start_training,
            bg="#27AE60",
            fg="white",
            activebackground="#229954",
            activeforeground="white",
            relief=tk.RAISED,
            bd=4,
            padx=18,
            pady=10,
            cursor="hand2",
        )
        train_button.grid(row=0, column=1, sticky="ew", padx=10)
        
        def on_close_training_window():
            """Обработчик закрытия окна обучения"""
            # Если обучение ещё идёт — не уничтожаем окно (иначе фоновой поток упадёт на Tk виджетах).
            t = getattr(self, "_training_thread", None)
            if t is not None and t.is_alive():
                # Свернём окно, чтобы не мешалось — обучение продолжится.
                try:
                    train_window.withdraw()
                except Exception:
                    pass
                messagebox.showinfo(
                    "Обучение идёт",
                    "Обучение ещё выполняется.\nОкно обучения свернуто, дождитесь завершения.\n"
                    "После завершения окно можно закрыть."
                )
                return

            # Перезагружаем модель после закрытия окна обучения
            self.initialize_ai()
            self.update_accuracy_display()

            # Закрываем окно
            train_window.destroy()
        
        close_button = tk.Button(
            control_frame,
            text="✖ Закрыть",
            font=("Arial", 13, "bold"),
            command=on_close_training_window,
            bg="#95A5A6",
            fg="white",
            activebackground="#7F8C8D",
            activeforeground="white",
            relief=tk.RAISED,
            bd=3,
            padx=18,
            pady=10,
            cursor="hand2",
        )
        close_button.grid(row=0, column=2, sticky="ew", padx=(10, 0))
        
        # Также обрабатываем закрытие через крестик
        train_window.protocol("WM_DELETE_WINDOW", on_close_training_window)
    
    def draw_board(self):
        """Нарисовать доску (белые шашки снизу) с улучшенной визуализацией"""
        if not hasattr(self, 'canvas') or not self.game:
            return
            
        self.canvas.delete("all")
        
        # Улучшенные цвета доски
        light_color = "#F0D9B5"  # Светлая клетка
        dark_color = "#B58863"   # Темная клетка
        
        # Рисуем клетки (переворачиваем доску: display_row = 7 - row)
        for row in range(8):
            for col in range(8):
                display_row = 7 - row  # Переворачиваем доску
                x1 = col * self.cell_size
                y1 = display_row * self.cell_size
                x2 = x1 + self.cell_size
                y2 = y1 + self.cell_size
                
                color = light_color if (row + col) % 2 == 0 else dark_color
                # Рисуем клетку с градиентом (имитация)
                self.canvas.create_rectangle(
                    x1, y1, x2, y2,
                    fill=color,
                    outline="#8B7355",
                    width=1
                )
                
                # Рисуем шашки с улучшенной визуализацией
                piece = self.game.board[row][col]
                if piece != 0:  # Используем 0 вместо Piece.EMPTY.value для совместимости
                    center_x = x1 + self.cell_size // 2
                    center_y = y1 + self.cell_size // 2
                    radius = self.cell_size // 3
                    
                    # Определяем тип шашки
                    if piece == 1:  # WHITE
                        fill_color = "#FFFFFF"
                        outline_color = "#CCCCCC"
                        shadow_color = "#E0E0E0"
                    elif piece == 2:  # WHITE_KING
                        fill_color = "#FFD700"
                        outline_color = "#FFA500"
                        shadow_color = "#FFE55C"
                    elif piece == 3:  # BLACK
                        fill_color = "#1A1A1A"
                        outline_color = "#000000"
                        shadow_color = "#2D2D2D"
                    else:  # BLACK_KING (4)
                        fill_color = "#8B4513"
                        outline_color = "#654321"
                        shadow_color = "#A0522D"
                    
                    # Тень для шашки
                    shadow_offset = 2
                    self.canvas.create_oval(
                        center_x - radius + shadow_offset,
                        center_y - radius + shadow_offset,
                        center_x + radius + shadow_offset,
                        center_y + radius + shadow_offset,
                        fill=shadow_color,
                        outline="",
                        width=0
                    )
                    
                    # Основная шашка
                    self.canvas.create_oval(
                        center_x - radius, center_y - radius,
                        center_x + radius, center_y + radius,
                        fill=fill_color,
                        outline=outline_color,
                        width=3
                    )
                    
                    # Внутренний круг для объема
                    inner_radius = radius * 0.7
                    if piece in [1, 2]:  # Белые шашки
                        inner_color = "#F5F5F5"
                    else:
                        inner_color = "#0A0A0A"
                    
                    self.canvas.create_oval(
                        center_x - inner_radius, center_y - inner_radius,
                        center_x + inner_radius, center_y + inner_radius,
                        fill=inner_color,
                        outline="",
                        width=0
                    )
                    
                    # Коронка для дамки
                    if piece in [2, 4]:  # Дамы
                        crown_color = "#FFD700" if piece == 2 else "#654321"
                        self.canvas.create_text(
                            center_x, center_y,
                            text="♛",
                            font=("Arial", int(radius * 1.2), "bold"),
                            fill=crown_color
                        )
        
        # Показываем возможные ходы для выбранной шашки
        if self.selected_piece and self.possible_moves:
            for move in self.possible_moves:
                from_row, from_col, to_row, to_col = move
                # Показываем только ходы для выбранной шашки
                if (from_row, from_col) == self.selected_piece:
                    display_to_row = 7 - to_row  # Переворачиваем координату
                    x1 = to_col * self.cell_size
                    y1 = display_to_row * self.cell_size
                    x2 = x1 + self.cell_size
                    y2 = y1 + self.cell_size
                    
                    # Определяем, это взятие или обычный ход
                    # Проверяем, есть ли вражеская шашка на пути для этого конкретного хода
                    piece_type = self.game.board[from_row][from_col]
                    is_king = piece_type in [2, 4]  # Дамы
                    is_capture = False
                    
                    if is_king:
                        # Для дамки проверяем, есть ли вражеская шашка на пути
                        dr = 1 if to_row > from_row else -1 if to_row < from_row else 0
                        dc = 1 if to_col > from_col else -1 if to_col < from_col else 0
                        
                        if dr != 0 and dc != 0:
                            enemy_pieces = [3, 4] if self.game.current_player == 1 else [1, 2]
                            for distance in range(1, abs(to_row - from_row)):
                                check_row = from_row + dr * distance
                                check_col = from_col + dc * distance
                                if self.game.board[check_row][check_col] in enemy_pieces:
                                    is_capture = True
                                    break
                    else:
                        # Обычная шашка - взятие на 2 клетки
                        is_capture = abs(to_row - from_row) == 2 and abs(to_col - from_col) == 2
                    
                    # Рисуем красный круг для взятия, зеленый для обычного хода
                    center_x = x1 + self.cell_size // 2
                    center_y = y1 + self.cell_size // 2
                    radius = self.cell_size // 6
                    
                    if is_capture:
                        # Взятие - красный цвет и больше размер, с подсветкой клетки
                        # Подсвечиваем всю клетку красным
                        self.canvas.create_rectangle(
                            x1 + 2, y1 + 2, x2 - 2, y2 - 2,
                            fill="", outline="red", width=3
                        )
                        # И рисуем красный круг
                        self.canvas.create_oval(
                            center_x - radius * 1.5, center_y - radius * 1.5,
                            center_x + radius * 1.5, center_y + radius * 1.5,
                            fill="red", outline="darkred", width=3
                        )
                    else:
                        # Обычный ход - зеленый цвет
                        self.canvas.create_oval(
                            center_x - radius, center_y - radius,
                            center_x + radius, center_y + radius,
                            fill="green", outline="darkgreen", width=2
                        )
        
        # Подсветка выбранной шашки
        if self.selected_piece:
            row, col = self.selected_piece
            display_row = 7 - row  # Переворачиваем координату
            x1 = col * self.cell_size
            y1 = display_row * self.cell_size
            x2 = x1 + self.cell_size
            y2 = y1 + self.cell_size
            self.canvas.create_rectangle(x1, y1, x2, y2, outline="yellow", width=4)
    
    def on_canvas_click(self, event):
        """Обработка клика на доске"""
        if not self.game or self.game.game_over:
            return
        
        col = event.x // self.cell_size
        display_row = event.y // self.cell_size
        # Преобразуем координату обратно (доска перевернута)
        row = 7 - display_row
        
        if self.game.current_player != 1:  # Не ход игрока
            return
        
        if self.selected_piece is None:
            # Выбор шашки
            piece = self.game.board[row][col]
            if piece in [1, 2]:  # Белые шашки
                self.selected_piece = (row, col)
                # Получаем возможные ходы для выбранной шашки
                self.update_possible_moves()
                self.draw_board()
        else:
            # Попытка сделать ход
            from_row, from_col = self.selected_piece
            
            # Проверяем, является ли выбранный ход допустимым
            move_found = False
            for move in self.possible_moves:
                if move[0] == from_row and move[1] == from_col and move[2] == row and move[3] == col:
                    move_found = True
                    break
            
            if move_found:
                # Сохраняем текущего игрока до хода
                player_before_move = self.game.current_player
                
                if self.game.make_move(from_row, from_col, row, col):
                    # Проверяем, было ли это взятие
                    was_capture = self.game.current_player == player_before_move
                    
                    if was_capture:
                        # Если это взятие и ход еще игрока, проверяем множественные взятия
                        # Обновляем выбранную шашку на новую позицию
                        self.selected_piece = (row, col)
                        self.update_possible_moves()
                        
                        # Проверяем, есть ли еще взятия для этой шашки
                        if self.possible_moves:
                            # Есть еще взятия - оставляем шашку выбранной
                            self.draw_board()
                            return
                    
                    # Обычный ход или нет больше взятий
                    self.selected_piece = None
                    self.possible_moves = []
                    self.draw_board()
                    self.update_game_status()
                    
                    if not self.game.game_over and self.game.current_player == -1:
                        # Ход ИИ
                        self.root.after(500, self.ai_move)
                else:
                    self.selected_piece = None
                    self.possible_moves = []
                    self.draw_board()
            else:
                # Неверный ход, снимаем выделение или выбираем новую шашку
                piece = self.game.board[row][col]
                if piece in [1, 2]:  # Белые шашки
                    self.selected_piece = (row, col)
                    self.update_possible_moves()
                else:
                    self.selected_piece = None
                    self.possible_moves = []
                self.draw_board()
    
    def update_possible_moves(self):
        """Обновить список возможных ходов для выбранной шашки"""
        if not self.selected_piece:
            self.possible_moves = []
            return
        
        row, col = self.selected_piece
        # Получаем все возможные ходы для игрока
        all_moves = self.game.get_valid_moves(1)  # 1 - белые (игрок)
        
        # Фильтруем ходы только для выбранной шашки
        self.possible_moves = [move for move in all_moves if move[0] == row and move[1] == col]
    
    def ai_move(self):
        """Ход ИИ с поддержкой множественных взятий"""
        if self.game.game_over or self.game.current_player != -1:
            return
        
        try:
            # Сохраняем текущего игрока до хода
            player_before_move = self.game.current_player
            
            # Усиленный поиск: ограничиваем время, чтобы UI не подвисал
            move = self.ai.get_move(self.game, -1, time_limit=0.6, max_depth=6)
            if move:
                from_row, from_col, to_row, to_col = move
                self.game.make_move(from_row, from_col, to_row, to_col)
                
                # Проверяем, было ли это взятие
                was_capture = self.game.current_player == player_before_move
                
                if was_capture:
                    # Если это взятие, проверяем, можно ли продолжить бить
                    # Проверяем, есть ли еще взятия для шашки на новой позиции
                    valid_moves = self.game.get_valid_moves(-1)
                    # Фильтруем только ходы с той же начальной позицией (продолжение взятия)
                    continuation_moves = [m for m in valid_moves if m[0] == to_row and m[1] == to_col]
                    
                    if continuation_moves:
                        # Есть еще взятия - продолжаем бить
                        self.draw_board()
                        self.update_game_status()
                        # Рекурсивно вызываем ai_move для следующего взятия
                        self.root.after(500, self.ai_move)
                        return
                
                # Обычный ход или нет больше взятий
                self.draw_board()
                self.update_game_status()
            else:
                # Если ИИ не может найти ход, игра заканчивается
                self.game.game_over = True
                self.game.winner = 1
                self.update_game_status()
        except Exception as e:
            print(f"Ошибка при ходе ИИ: {e}")
            # В случае ошибки делаем случайный ход
            valid_moves = self.game.get_valid_moves(-1)
            if valid_moves:
                move = random.choice(valid_moves)
                self.game.make_move(*move)
                self.draw_board()
                self.update_game_status()
    
    def update_game_status(self):
        """Обновить статус игры"""
        if not hasattr(self, 'current_player_label'):
            return
            
        if self.game.game_over:
            if self.game.winner is None:
                winner_text = "Ничья!"
            else:
                winner_text = "Белые выиграли!" if self.game.winner == 1 else "Черные выиграли!"
            self.current_player_label.config(text=winner_text, fg="red")
            messagebox.showinfo("Игра окончена", winner_text)
        else:
            player_text = "Ход: Белые (Вы)" if self.game.current_player == 1 else "Ход: Черные (ИИ)"
            self.current_player_label.config(text=player_text, fg="#ECF0F1")
    
    def reset_game(self, window):
        """Начать новую игру"""
        self.game = CheckersGame()
        self.selected_piece = None
        self.possible_moves = []
        self.draw_board()
        self.update_game_status()


def main():
    root = tk.Tk()
    app = CheckersGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()