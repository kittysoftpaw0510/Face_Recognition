"""
Command Line Interface for Face Recognition Model Evaluation

Provides clean, easy-to-use commands for running evaluations.
"""

import argparse
import sys
import logging
from pathlib import Path
from typing import List, Optional

from .config import Config
from .evaluation import Evaluator
from .utils import setup_logging


def create_parser() -> argparse.ArgumentParser:
    """Create the main argument parser."""
    parser = argparse.ArgumentParser(
        prog='face-eval',
        description='Face Recognition Model Evaluation for iOS Deployment',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate all models
  face-eval --seeds data/seeds --gallery data/gallery

  # Evaluate specific models
  face-eval --seeds data/seeds --gallery data/gallery --models buffalo_l mobilefacenet

  # Evaluation with data cleaning
  face-eval --seeds data/seeds --gallery data/gallery --clean

  # Custom configuration
  face-eval --seeds data/seeds --gallery data/gallery --config custom.yaml

  # Generate Core ML models
  face-eval --seeds data/seeds --gallery data/gallery --coreml

For more information, visit: https://github.com/face-recognition/bakeoff
        """
    )
    
    # Required arguments
    parser.add_argument(
        '--seeds',
        type=str,
        required=True,
        help='Path to seed images directory'
    )
    
    parser.add_argument(
        '--gallery', 
        type=str,
        required=True,
        help='Path to gallery images directory'
    )
    
    # Optional arguments
    parser.add_argument(
        '--config',
        type=str,
        default='config/models.yaml',
        help='Configuration file path (default: config/models.yaml)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='outputs',
        help='Output directory (default: outputs)'
    )
    
    # Removed --tier2 flag as all models are now unified
    
    parser.add_argument(
        '--clean',
        action='store_true',
        help='Enable data cleaning (remove noisy images)'
    )
    
    parser.add_argument(
        '--coreml',
        action='store_true',
        help='Generate Core ML models for top performers'
    )
    
    parser.add_argument(
        '--models',
        nargs='+',
        help='Specific models to evaluate (default: all available models)'
    )
    
    parser.add_argument(
        '--detector',
        choices=['apple_vision', 'retinaface_mnet025', 'retinaface_r50'],
        default='retinaface_mnet025',
        help='Face detector to use (default: retinaface_mnet025)'
    )
    
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--quiet', '-q',
        action='store_true',
        help='Suppress output except errors'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version=f'%(prog)s 1.0.0'
    )
    
    return parser


def validate_args(args: argparse.Namespace) -> bool:
    """Validate command line arguments."""
    errors = []
    
    # Check required paths exist
    if not Path(args.seeds).exists():
        errors.append(f"Seeds directory not found: {args.seeds}")
    
    if not Path(args.gallery).exists():
        errors.append(f"Gallery directory not found: {args.gallery}")
    
    if not Path(args.config).exists():
        errors.append(f"Configuration file not found: {args.config}")
    
    # Check conflicting options
    if args.verbose and args.quiet:
        errors.append("Cannot use both --verbose and --quiet")
    
    if errors:
        for error in errors:
            print(f"Error: {error}", file=sys.stderr)
        return False
    
    return True


def main():
    """Main CLI entry point."""
    parser = create_parser()
    args = parser.parse_args()
    
    # Setup logging
    if args.quiet:
        log_level = logging.ERROR
    elif args.verbose:
        log_level = logging.DEBUG
    else:
        log_level = logging.INFO
    
    setup_logging(level=log_level)
    logger = logging.getLogger(__name__)
    
    # Validate arguments
    if not validate_args(args):
        sys.exit(1)
    
    try:
        # Load configuration
        logger.info("Loading configuration...")
        config = Config.from_file(args.config)
        
        # Create evaluator
        logger.info("Initializing evaluator...")
        evaluator = Evaluator(
            config=config,
            output_dir=args.output,
            enable_cleaning=args.clean,
            enable_coreml=args.coreml,
            detector=args.detector
        )
        
        # Run evaluation
        logger.info("Starting evaluation...")
        results = evaluator.run(
            seeds_dir=args.seeds,
            gallery_dir=args.gallery,
            models=args.models
        )
        
        # Print summary
        print("\n" + "="*60)
        print("🎉 EVALUATION COMPLETE")
        print("="*60)
        print(f"📊 Models evaluated: {len(results)}")
        print(f"📁 Results saved to: {args.output}")
        print(f"🏆 Best model: {results.get('best_model', 'TBD')}")
        print(f"📱 iOS ready: {results.get('ios_ready_count', 0)} models")
        print("="*60)
        
        # Show next steps
        print("\n🚀 Next Steps:")
        print(f"  1. View results: open {args.output}/model_comparison.csv")
        print("  2. Launch dashboard: face-dashboard")
        print("  3. Check Core ML models: ls outputs/coreml/")
        
    except KeyboardInterrupt:
        logger.info("Evaluation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
