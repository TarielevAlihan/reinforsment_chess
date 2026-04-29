"""
ChessAI - Simple Flask Server
Запуск из корневой папки проекта:
    python -m web.App

Или из папки web:
    cd web
    python App.py
"""

from flask import Flask, render_template, jsonify, request, send_file
from flask_cors import CORS
import chess
import numpy as np
import os
import sys

# ════════════════════════════════════════════════════════════════
# Добавить корневую папку в path
# ════════════════════════════════════════════════════════════════
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_root)

print(f"📁 Project root: {project_root}")
print(f"📁 Current dir: {os.getcwd()}")

# ════════════════════════════════════════════════════════════════
# Инициализация Flask
# ════════════════════════════════════════════════════════════════
template_dir = os.path.join(project_root, 'templates')
app = Flask(__name__, template_folder=template_dir)
CORS(app)

# ════════════════════════════════════════════════════════════════
# Загрузить агента
# ════════════════════════════════════════════════════════════════
agent = None

try:
    from core.agent import DQNAgent
    print("✅ DQNAgent imported successfully")
    
    # Создать агента
    agent = DQNAgent(agent_name="AI_Black")
    
    # Путь к модели
    model_path = os.path.join(project_root, 'checkpoints', 'agent2_epoch_final_10000.h5')
    
    if os.path.exists(model_path):
        agent.load_model(model_path)
        print(f"✅ Agent loaded from: {model_path}")
        print(f"   Epsilon: {agent.epsilon:.3f}")
    else:
        print(f"⚠️  Model not found at: {model_path}")
        print(f"   Available checkpoints: {os.listdir(os.path.dirname(model_path)) if os.path.exists(os.path.dirname(model_path)) else 'None'}")
        agent = None
        
except Exception as e:
    print(f"❌ Error loading agent: {e}")
    import traceback
    traceback.print_exc()
    agent = None


# ════════════════════════════════════════════════════════════════
# Простой класс для игры
# ════════════════════════════════════════════════════════════════
class Game:
    def __init__(self):
        self.board = chess.Board()
    
    def legal_moves(self):
        return list(self.board.legal_moves)
    
    def make_move(self, move_str):
        try:
            move = chess.Move.from_uci(move_str)
            if move in self.board.legal_moves:
                self.board.push(move)
                return True
        except:
            pass
        return False
    
    def get_fen(self):
        return self.board.fen()
    
    def is_over(self):
        return self.board.is_game_over()
    
    def result(self):
        r = self.board.result()
        if r == "1-0": return 1.0
        if r == "0-1": return -1.0
        return 0.0
    
    def reset(self):
        self.board = chess.Board()


# ════════════════════════════════════════════════════════════════
# Глобальная переменная игры
# ════════════════════════════════════════════════════════════════
game = Game()


# ════════════════════════════════════════════════════════════════
# Функция для получения хода от агента
# ════════════════════════════════════════════════════════════════
def get_ai_move():
    """Получить ход от агента"""
    legal_moves = game.legal_moves()
    
    if not legal_moves:
        return None
    
    # Если агента нет - случайный ход
    if agent is None:
        import random
        return str(random.choice(legal_moves))
    
    try:
        # Кодируем состояние доски
        state = np.zeros(64, dtype=np.float32)
        piece_values = {
            chess.PAWN: 1, chess.KNIGHT: 2, chess.BISHOP: 3,
            chess.ROOK: 4, chess.QUEEN: 5, chess.KING: 6
        }
        
        for sq in chess.SQUARES:
            piece = game.board.piece_at(sq)
            if piece:
                val = piece_values[piece.piece_type]
                state[sq] = val if piece.color == chess.WHITE else -val
        
        # Получить ход от агента
        move = agent.select_action(state, legal_moves, training=False)
        return str(move) if move else str(legal_moves[0])
        
    except Exception as e:
        print(f"Error in AI: {e}")
        import random
        return str(random.choice(legal_moves))


# ════════════════════════════════════════════════════════════════
# ROUTES (API endpoints)
# ════════════════════════════════════════════════════════════════

@app.route('/')
def index():
    """Главная страница"""
    return render_template('chess_website.html')


@app.route('/api/new-game', methods=['POST'])
def new_game():
    """Начать новую игру"""
    game.reset()
    return jsonify({'success': True, 'fen': game.get_fen()})


@app.route('/api/move', methods=['POST'])
def make_move():
    """Сделать ход игрока и получить ход AI"""
    data = request.json
    player_move = data.get('move')
    
    # Проверить ход игрока
    if not game.make_move(player_move):
        return jsonify({'success': False, 'error': 'Invalid move'}), 400
    
    # Проверить конец игры
    if game.is_over():
        return jsonify({
            'success': True,
            'fen': game.get_fen(),
            'game_over': True,
            'result': game.result()
        })
    
    # Ход AI
    ai_move = get_ai_move()
    if not ai_move:
        return jsonify({
            'success': True,
            'fen': game.get_fen(),
            'game_over': True,
            'result': game.result()
        })
    
    game.make_move(ai_move)
    
    # Проверить конец игры после AI
    if game.is_over():
        return jsonify({
            'success': True,
            'fen': game.get_fen(),
            'ai_move': ai_move,
            'game_over': True,
            'result': game.result()
        })
    
    return jsonify({
        'success': True,
        'fen': game.get_fen(),
        'ai_move': ai_move,
        'game_over': False
    })


@app.route('/api/status', methods=['GET'])
def status():
    """Получить статус"""
    return jsonify({
        'agent_loaded': agent is not None,
        'game_over': game.is_over(),
        'fen': game.get_fen()
    })


# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════

if __name__ == '__main__':
    print("\n" + "="*60)
    print("ChessAI Server")
    print("="*60)
    print(f"Agent loaded: {agent is not None}")
    print(f"Template dir: {template_dir}")
    print(f"Template exists: {os.path.exists(os.path.join(template_dir, 'chess_website.html'))}")
    print("\nOpen: http://localhost:5000")
    print("="*60 + "\n")
    
    app.run(debug=True, host='127.0.0.1', port=5000)