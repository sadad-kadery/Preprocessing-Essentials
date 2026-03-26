
    """Print a formatted section header."""
    print(f"\n{'='*80}")
    print(f"{title:^80}")
    print(f"{'='*80}\n")


def step_1_load_data():
    """Step 1: Load and display the raw data."""
    print_header("Step 1: Load Sample Data")
    
    data = load_sample_data()