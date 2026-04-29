import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import argparse
from datetime import datetime

from core.agent import DQNAgent
from train import ChessTrainer, RewardShaper
from core.chess_game import ChessGame
import chess


def train_fast(num_games: int = 10000, batch_size: int = 32, load_models: bool = True,
              training_batches_per_game: int = 10):
    print("\n" + "="*80)
    print(f"{'TRAINING':^80}")
    print("="*80)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Target: {num_games} games")
    print(f"Batch size: {batch_size}")
    print(f"Training batches per game: {training_batches_per_game}")
    print("="*80 + "\n")
    
    print("Creating agents...")
    agent1 = DQNAgent(agent_name="Agent1_White")
    agent2 = DQNAgent(agent_name="Agent2_Black")
    
    checkpoint_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    if load_models:
        print("Loading previous models...")
        model_files1 = sorted(glob.glob(os.path.join(checkpoint_dir, 'agent1_epoch_final_10000.h5')))
        model_files2 = sorted(glob.glob(os.path.join(checkpoint_dir, 'agent2_epoch_final_10000.h5')))
        
        if model_files1:
            latest_model1 = model_files1[-1]
            print(f"  Loading: {os.path.basename(latest_model1)}")
            try:
                agent1.load_model(latest_model1)
                print(f"  ✓ Agent1 loaded")
            except Exception as e:
                print(f"  ✗ Failed: {e}")
        
        if model_files2:
            latest_model2 = model_files2[-1]
            print(f"  Loading: {os.path.basename(latest_model2)}")
            try:
                agent2.load_model(latest_model2)
                print(f"  ✓ Agent2 loaded")
            except Exception as e:
                print(f"  ✗ Failed: {e}")
    
    print("✓ Ready!\n")
    
    reward_shaper = RewardShaper()
    trainer = ChessTrainer(agent1, agent2, reward_shaper)
    
    stats = {
        'agent1_wins': 0,
        'agent2_wins': 0,
        'draws': 0,
        'total_games': 0,
    }
    
    print(f"Training {num_games} games...")
    print("-" * 80)
    
    try:
        games_trained = 0
        
        while games_trained < num_games:
            # Сыграть одну игру
            result, game_length = trainer.play_game(training=True)
            
            stats['total_games'] += 1
            
            if result == 1.0:
                stats['agent1_wins'] += 1
            elif result == -1.0:
                stats['agent2_wins'] += 1
            else:
                stats['draws'] += 1
            
            # ИСПРАВЛЕНО: обучиться на НЕСКОЛЬКИХ батчах за игру
            for _ in range(training_batches_per_game):
                # ИСПРАВЛЕНО: проверять размер против batch_size, не 100
                if len(agent1.replay_buffer) >= batch_size:
                    agent1.replay(batch_size=batch_size)
                    # update_target_model() вызывается АВТОМАТИЧЕСКИ в replay()!
                
                if len(agent2.replay_buffer) >= batch_size:
                    agent2.replay(batch_size=batch_size)
                    # update_target_model() вызывается АВТОМАТИЧЕСКИ в replay()!
            
            # decay_epsilon один раз за игру
            agent1.decay_epsilon()
            agent2.decay_epsilon()
            
            # УДАЛЕНО: не вызывать update_target_model() вручную!
            # Это происходит автоматически в replay() каждые 500 батчей
            
            games_trained += 1
            
            # Логирование каждые 100 игр
            if games_trained % 100 == 0:
                total = stats['total_games']
                agent1_wr = stats['agent1_wins'] / total if total > 0 else 0
                agent2_wr = stats['agent2_wins'] / total if total > 0 else 0
                draw_rate = stats['draws'] / total if total > 0 else 0
                print(f"Games: {games_trained:5d}/{num_games} | "
                      f"Agent1: {agent1_wr*100:5.1f}% | "
                      f"Agent2: {agent2_wr*100:5.1f}% | "
                      f"Draws: {draw_rate*100:5.1f}% | "
                      f"ε: {agent1.epsilon:.3f}")
            
            # Промежуточный график каждые 1000 игр
            if games_trained % 1000 == 0 and games_trained > 0:
                print(f"  📊 Saving progress plot at {games_trained} games...")
                trainer.plot_rewards(
                    save_path=os.path.join(checkpoint_dir, f"reward_progress_{games_trained}.png"),
                    smooth_window=100
                )
        
        # Финальное сохранение
        print("\n" + "-" * 80)
        print("Saving final checkpoint...")
        trainer.save_checkpoint(checkpoint_dir, f'final_{games_trained}')
        
        # Финальный график
        print("📊 Creating final reward progress plot...")
        trainer.plot_rewards(
            save_path=os.path.join(checkpoint_dir, f"reward_progress_final_{games_trained}.png"),
            smooth_window=100
        )
        
        print("-" * 80)
        print(f"\n{'='*80}")
        print(f"{'✅ TRAINING COMPLETE ✅':^80}")
        print(f"{'='*80}")
        
        total = stats['total_games']
        if total > 0:
            print(f"Total games:      {games_trained}")
            print(f"Agent1 win rate:  {stats['agent1_wins']/total*100:.2f}%")
            print(f"Agent2 win rate:  {stats['agent2_wins']/total*100:.2f}%")
            print(f"Draw rate:        {stats['draws']/total*100:.2f}%")
            print(f"Final epsilon:    {agent1.epsilon:.4f}")
        
        print(f"\nModels saved to:     checkpoints/")
        print(f"Plots saved to:      checkpoints/")
        print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"{'='*80}\n")
        
    except KeyboardInterrupt:
        print(f"\n\n⏹️  Training stopped by user at {games_trained} games")
        trainer.save_checkpoint(checkpoint_dir, f'stopped_{games_trained}')
        trainer.plot_rewards(
            save_path=os.path.join(checkpoint_dir, f"reward_progress_stopped_{games_trained}.png"),
            smooth_window=50
        )


def main():
    parser = argparse.ArgumentParser(
        description='Fast Chess RL Training'
    )
    parser.add_argument('--games', type=int, default=1000,
                       help='Number of games to train (default: 1000)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--no-load', action='store_true',
                       help='Start fresh (do not load previous models)')
    parser.add_argument('--batches-per-game', type=int, default=10,
                       help='Training batches per game (default: 10)')
    
    args = parser.parse_args()
    
    train_fast(
        num_games=args.games,
        batch_size=args.batch_size,
        load_models=not args.no_load,
        training_batches_per_game=args.batches_per_game
    )


if __name__ == '__main__':
    main()