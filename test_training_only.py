from main import ProductionOrchestrator
import logging

logging.basicConfig(level=logging.INFO)


def test_training_only():
    """Test just the training pipeline"""
    print("Testing training pipeline only...")

    orchestrator = ProductionOrchestrator("config.json")

    print("Starting model training...")
    results = orchestrator.train_models()

    print("\nTraining Results:")
    for timeframe, result in results.items():
        status = result['status']
        print(f"  {timeframe}: {status}")
        if status == 'success':
            print(f"    Model saved to: {result['model_path']}")

    print("\nTraining completed! No production system started.")


if __name__ == "__main__":
    test_training_only()