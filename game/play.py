import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pygame
import chess
import glob
from core.agent import DQNAgent


class ChessGUI:
    """Chess game GUI with mouse input"""
    
    # Colors
    DARK_SQUARE = (118, 150, 86)
    LIGHT_SQUARE = (238, 238, 210)
    HIGHLIGHT_COLOR = (186, 202, 43)
    MOVE_COLOR = (246, 246, 130)
    CHECK_COLOR = (255, 100, 100)
    
    def __init__(self, square_size=80, ai_delay=1.0):
        """
        Initialize chess GUI.
        
        Args:
            square_size: Size of each square in pixels
            ai_delay: Delay for AI move in seconds
        """
        pygame.init()
        
        self.square_size = square_size
        self.board_size = square_size * 8
        self.ai_delay = ai_delay
        
        # Window setup
        self.window = pygame.display.set_mode((self.board_size + 300, self.board_size))
        pygame.display.set_caption("Chess vs AI - Click to Move")
        self.clock = pygame.time.Clock()
        self.font_large = pygame.font.Font(None, 32)
        self.font_small = pygame.font.Font(None, 24)
        
        # Game state
        self.board = chess.Board()
        self.selected_square = None
        self.legal_moves = []
        self.game_over = False
        self.result_message = ""
        
        # Load AI
        self.agent = self._load_agent()
        
    def _load_agent(self):
        print("Loading AI agent...")
        agent = DQNAgent(agent_name="AI (Black)")
        
        # Find latest model
        checkpoint_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checkpoints')
        if os.path.exists(checkpoint_dir):
            model_files = sorted(glob.glob(os.path.join(checkpoint_dir, 'agent2_epoch_final_10000.h5')))
            if model_files:
                latest_model = model_files[-1]
                print(f"Loading model: {latest_model}")
                try:
                    agent.load_model(latest_model)
                    print("✓ AI loaded successfully!")
                except Exception as e:
                    print(f"Could not load model: {e}")
                    print("Using random AI")
            else:
                print("No trained models found. Using random moves.")
        else:
            print("Checkpoints directory not found. Using random moves.")
        
        agent.epsilon = 0.0  # No exploration, use best policy
        return agent
    
    def _draw_board(self):
        """Draw chessboard"""
        for row in range(8):
            for col in range(8):
                x = col * self.square_size
                y = row * self.square_size
                
                # Determine square color
                is_light = (row + col) % 2 == 0
                if is_light:
                    color = self.LIGHT_SQUARE
                else:
                    color = self.DARK_SQUARE
                
                # Highlight selected square
                square_index = (7 - row) * 8 + col
                if self.selected_square is not None and self.selected_square == square_index:
                    color = self.HIGHLIGHT_COLOR
                
                # Highlight legal move destinations
                elif self.selected_square is not None:
                    for move in self.legal_moves:
                        if move.to_square == square_index:
                            color = self.MOVE_COLOR
                            break
                
                # Highlight king in check
                if self.board.is_check() and self.board.king(self.board.turn) == square_index:
                    color = self.CHECK_COLOR
                
                pygame.draw.rect(self.window, color, (x, y, self.square_size, self.square_size))
                pygame.draw.rect(self.window, (0, 0, 0), (x, y, self.square_size, self.square_size), 1)
    
    def _draw_pieces(self):
        """Draw chess pieces with icons"""
        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece is None:
                continue
            
            # Convert square to board coordinates
            row = 7 - (square // 8)
            col = square % 8
            x = col * self.square_size + self.square_size // 2
            y = row * self.square_size + self.square_size // 2
            
            # Draw piece icon
            self._draw_piece_icon(piece, x, y)
    
    def _draw_piece_icon(self, piece, x, y):
        size = self.square_size // 3
        color = (255, 255, 255) if piece.color else (50, 50, 50)
        edge_color = (0, 0, 0) if piece.color else (200, 200, 200)
        
        if piece.piece_type == chess.PAWN:
            # Draw pawn: circle on top of rectangle
            pygame.draw.rect(self.window, color, (x - size//2, y + size//2, size, size//2), 0)
            pygame.draw.circle(self.window, color, (x, y - size//3), size//2)
            pygame.draw.rect(self.window, edge_color, (x - size//2, y + size//2, size, size//2), 2)
            pygame.draw.circle(self.window, edge_color, (x, y - size//3), size//2, 2)
        
        elif piece.piece_type == chess.ROOK:
            # Draw rook: castle shape
            pygame.draw.rect(self.window, color, (x - size, y - size//2, 2*size, size), 0)
            # Battlements
            for i in [-1, 0, 1]:
                pygame.draw.rect(self.window, color, (x + i*size//2 - size//6, y - size, size//3, size//2), 0)
            pygame.draw.rect(self.window, edge_color, (x - size, y - size//2, 2*size, size), 2)
        
        elif piece.piece_type == chess.KNIGHT:
            # Draw knight: L shape
            points = [
                (x - size//2, y + size//2),
                (x, y - size//2),
                (x + size//2, y),
                (x + size//2, y + size//2)
            ]
            pygame.draw.polygon(self.window, color, points)
            pygame.draw.polygon(self.window, edge_color, points, 2)
        
        elif piece.piece_type == chess.BISHOP:
            # Draw bishop: triangle with point
            points = [
                (x, y - size),
                (x - size//2, y + size//2),
                (x + size//2, y + size//2)
            ]
            pygame.draw.polygon(self.window, color, points)
            pygame.draw.polygon(self.window, edge_color, points, 2)
            pygame.draw.circle(self.window, edge_color, (x, y - size), 3)
        
        elif piece.piece_type == chess.QUEEN:
            # Draw queen: crown shape
            points = [
                (x, y - size),
                (x - size//2, y),
                (x - size//4, y + size//2),
                (x + size//4, y + size//2),
                (x + size//2, y),
            ]
            pygame.draw.polygon(self.window, color, points)
            pygame.draw.polygon(self.window, edge_color, points, 2)
            # Crown points
            for px in [-size//2, 0, size//2]:
                pygame.draw.circle(self.window, edge_color, (x + px, y - size//2), 3)
        
        elif piece.piece_type == chess.KING:
            # Draw king: crown with cross
            pygame.draw.rect(self.window, color, (x - size//2, y - size//4, size, size//2), 0)
            pygame.draw.rect(self.window, edge_color, (x - size//2, y - size//4, size, size//2), 2)
            # Cross on top
            pygame.draw.line(self.window, edge_color, (x, y - size), (x, y - size//2), 3)
            pygame.draw.line(self.window, edge_color, (x - size//4, y - 3*size//4), (x + size//4, y - 3*size//4), 3)
    
    def _draw_status(self):
        panel_x = self.board_size + 10
        
        # Title
        title = self.font_large.render("Chess vs AI", True, (0, 0, 0))
        self.window.blit(title, (panel_x, 20))
        
        # Current turn
        turn_text = "Your turn (White)" if self.board.turn else "AI turn (Black)"
        turn_color = (0, 150, 0) if self.board.turn else (150, 0, 0)
        turn_label = self.font_small.render(turn_text, True, turn_color)
        self.window.blit(turn_label, (panel_x, 80))
        
        # Move count
        move_text = f"Moves: {self.board.fullmove_number}"
        move_label = self.font_small.render(move_text, True, (0, 0, 0))
        self.window.blit(move_label, (panel_x, 120))
        
        # Game status
        if self.game_over:
            status_text = self.font_small.render(self.result_message, True, (200, 0, 0))
            self.window.blit(status_text, (panel_x, 160))
        elif self.board.is_check():
            check_text = self.font_small.render("CHECK!", True, (200, 0, 0))
            self.window.blit(check_text, (panel_x, 160))
        
        # Instructions
        instructions = [
            "Click piece to select",
            "Click square to move",
            "Press R to reset",
            "Press Q to quit"
        ]
        
        y = 220
        for instruction in instructions:
            instr_label = self.font_small.render(instruction, True, (100, 100, 100))
            self.window.blit(instr_label, (panel_x, y))
            y += 30
    
    def _square_from_pos(self, x, y):
        if x < 0 or x >= self.board_size or y < 0 or y >= self.board_size:
            return None
        
        col = x // self.square_size
        row = 7 - (y // self.square_size)
        return row * 8 + col
    
    def _handle_click(self, x, y):
        square = self._square_from_pos(x, y)
        if square is None:
            return
        
        # If no piece selected, select one
        if self.selected_square is None:
            piece = self.board.piece_at(square)
            if piece is not None and piece.color == chess.WHITE:
                self.selected_square = square
                # Get legal moves from this square
                self.legal_moves = [move for move in self.board.legal_moves 
                                   if move.from_square == square]
        else:
            # Try to move
            move = None
            for legal_move in self.legal_moves:
                if legal_move.to_square == square:
                    move = legal_move
                    break
            
            if move:
                self.board.push(move)
                self.selected_square = None
                self.legal_moves = []
                self._check_game_status()
                
                # AI move
                if not self.game_over and not self.board.turn:
                    pygame.time.wait(int(self.ai_delay * 1000))
                    self._ai_move()
                    self._check_game_status()
            else:
                # Deselect or select new piece
                piece = self.board.piece_at(square)
                if piece is not None and piece.color == chess.WHITE:
                    self.selected_square = square
                    self.legal_moves = [move for move in self.board.legal_moves 
                                       if move.from_square == square]
                else:
                    self.selected_square = None
                    self.legal_moves = []
    
    def _ai_move(self):
        try:
            state = self._get_board_state()
            legal_moves_list = list(self.board.legal_moves)
            
            if not legal_moves_list:
                return
            
            # Get AI action
            action = self.agent.select_action(state, legal_moves_list, training=False)
            self.board.push(action)
        except Exception as e:
            print(f"AI move error: {e}")
            # Fallback to random move
            import random
            legal_moves_list = list(self.board.legal_moves)
            if legal_moves_list:
                self.board.push(random.choice(legal_moves_list))
    
    def _get_board_state(self):
        state = []
        for square in chess.SQUARES:
            piece = self.board.piece_at(square)
            if piece is None:
                state.append(0)
            else:
                value = piece.piece_type
                if not piece.color:
                    value = -value
                state.append(value)
        
        import numpy as np
        return np.array(state, dtype=np.float32)
    
    def _check_game_status(self):
        if self.board.is_checkmate():
            self.game_over = True
            if self.board.turn:
                self.result_message = "Black wins! (Checkmate)"
            else:
                self.result_message = "White wins! (Checkmate)"
        elif self.board.is_stalemate():
            self.game_over = True
            self.result_message = "Draw! (Stalemate)"
        elif self.board.is_insufficient_material():
            self.game_over = True
            self.result_message = "Draw! (Insufficient)"
        elif self.board.fullmove_number > 200:
            self.game_over = True
            self.result_message = "Draw! (200 moves)"
    
    def reset(self):
        self.board = chess.Board()
        self.selected_square = None
        self.legal_moves = []
        self.game_over = False
        self.result_message = ""
    
    def draw(self):

        self.window.fill((255, 255, 255))
        self._draw_board()
        self._draw_pieces()
        self._draw_status()
        pygame.display.flip()
    
    def run(self):
        print("\n🎮 Chess GUI Started!")
        print("Click pieces to move. Press R to reset, Q to quit.\n")
        
        running = True
        while running:
            self.clock.tick(60)
            
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:  # Left click
                        self._handle_click(event.pos[0], event.pos[1])
                
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        self.reset()
                    elif event.key == pygame.K_q:
                        running = False
            
            self.draw()
        
        pygame.quit()
        print("\n✓ Game closed")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Chess GUI vs AI')
    parser.add_argument('--delay', type=float, default=1.0,
                       help='Delay for AI move (default: 1.0 sec)')
    parser.add_argument('--size', type=int, default=80,
                       help='Square size in pixels (default: 80)')
    
    args = parser.parse_args()
    
    gui = ChessGUI(square_size=args.size, ai_delay=args.delay)
    gui.run()


if __name__ == '__main__':
    main()
