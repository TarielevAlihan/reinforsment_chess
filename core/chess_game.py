import chess
import numpy as np
from typing import List, Tuple, Optional


class ChessGame:
    def __init__(self):
        self.board = chess.Board()
        self.move_history = []
        self.initial_state = None
    def get_state(self) -> np.ndarray:
        state = np.zeros(64, dtype=np.float32)
        piece_values = {
            chess.PAWN: 1,
            chess.KNIGHT: 2,
            chess.BISHOP: 3,
            chess.ROOK: 4,
            chess.QUEEN: 5,
            chess.KING: 6
        }
        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece:
                value = piece_values[piece.piece_type]
                state[square] = value if piece.color == chess.WHITE else -value 
        return state
    
    def get_legal_moves(self) -> List[chess.Move]:
        return list(self.board.legal_moves)
    
    def make_move(self, move: chess.Move) -> bool:
        if move in self.board.legal_moves:
            self.board.push(move)
            self.move_history.append(move)
            return True
        return False
    
    def is_game_over(self) -> bool:
        return self.board.is_game_over()
    def get_game_result(self) -> float:
        result = self.board.result()
        if result == "1-0":
            return 1.0  # White won
        elif result == "0-1":
            return -1.0  # Black won
        else:
            return 0.0  # Draw
        
    def is_checkmate(self) -> bool:
        return self.board.is_checkmate()
    
    def is_stalemate(self) -> bool:
        return self.board.is_stalemate()
    
    def is_check(self) -> bool:
        return self.board.is_check()
    
    def turn(self) -> bool:
        return self.board.turn
    
    def reset(self):
        self.board = chess.Board()
        self.move_history = []
    
    def get_fen(self) -> str:
        return self.board.fen()
    
    def load_fen(self, fen: str):
        self.board = chess.Board(fen)
        self.move_history = []
    
    def move_to_index(self, move: chess.Move) -> int:
        return move.from_square * 64 + move.to_square
    
    def index_to_move(self, from_square: int, to_square: int) -> Optional[chess.Move]:
        try:
            move = chess.Move(from_square, to_square)
            if move in self.board.legal_moves:
                return move
        except:
            pass
        return None
    
    def get_num_legal_moves(self) -> int:
        return len(self.get_legal_moves())
    
    def __repr__(self):
        return f"ChessGame(FEN: {self.get_fen()})"
