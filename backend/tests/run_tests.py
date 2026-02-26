"""
Test runner for the backend module.

Runs all backend tests with detailed reporting.

Usage:
    python run_tests.py                    # Run all tests
    python run_tests.py --verbose          # Verbose output
    python run_tests.py --module test_hands_data  # Run specific module
"""

import sys
import unittest
import argparse
from pathlib import Path


def discover_tests(test_dir: str = '.') -> unittest.TestSuite:
    """Discover all tests in the specified directory"""
    loader = unittest.TestLoader()
    # Look for test files in backend/tests/
    suite = loader.discover(
        start_dir=test_dir,
        pattern='test_*.py',
        top_level_dir='.'
    )
    return suite


def run_all_tests(verbosity: int = 2) -> unittest.TestResult:
    """Run all discovered tests"""
    runner = unittest.TextTestRunner(verbosity=verbosity, stream=sys.stdout)
    suite = discover_tests('backend/tests')
    result = runner.run(suite)
    return result


def run_specific_module(module_name: str, verbosity: int = 2) -> unittest.TestResult:
    """Run tests from a specific module"""
    try:
        # Convert module name to test class name
        test_module = f'test_{module_name}' if not module_name.startswith('test_') else module_name
        
        loader = unittest.TestLoader()
        suite = loader.loadTestsFromName(f'backend.tests.{test_module}')
        runner = unittest.TextTestRunner(verbosity=verbosity, stream=sys.stdout)
        result = runner.run(suite)
        return result
    except Exception as e:
        print(f"Error loading test module '{module_name}': {e}")
        sys.exit(1)


def print_summary(result: unittest.TestResult):
    """Print a summary of test results"""
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    
    if result.wasSuccessful():
        print("\n✓ All tests passed!")
        return 0
    else:
        print("\n✗ Some tests failed")
        return 1


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description='Run backend tests'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose output'
    )
    parser.add_argument(
        '--module', '-m',
        type=str,
        help='Run specific test module (e.g., hands_data, action)'
    )
    parser.add_argument(
        '--list', '-l',
        action='store_true',
        help='List all available test modules'
    )
    
    args = parser.parse_args()
    
    # List available tests
    if args.list:
        test_dir = Path('backend/tests')
        if test_dir.exists():
            test_files = sorted(test_dir.glob('test_*.py'))
            print("Available test modules:")
            for f in test_files:
                module_name = f.stem.replace('test_', '')
                print(f"  - {module_name}")
        return 0
    
    verbosity = 2 if args.verbose else 1
    
    # Run tests
    if args.module:
        print(f"\nRunning tests from '{args.module}'...")
        result = run_specific_module(args.module, verbosity=verbosity)
    else:
        print("\nDiscovering and running all backend tests...")
        result = run_all_tests(verbosity=verbosity)
    
    # Print summary and exit with appropriate code
    exit_code = print_summary(result)
    sys.exit(exit_code)


if __name__ == '__main__':
    main()
