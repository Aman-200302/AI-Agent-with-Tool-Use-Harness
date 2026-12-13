def is_prime(num: int) -> bool:
    """
    Check if a number is a prime.
    
    Args:
        num: The number to check
        
    Returns:
        True if the number is prime, False otherwise.
    """
    # 1 is not prime
    if num <= 1:
        return False
    
    # 2 is the only even prime number
    if num == 2:
        return True
    
    # Check for factors from 3 up to sqrt(num)
    # Only odd numbers are considered
    for i in range(3, int(num**0.5) + 1, 2):
        if num % i == 0:
            return False
            
    return True


def is_prime_range(start: int, end: int) -> set:
    """
    Return a set of prime numbers in the range [start, end].
    
    Args:
        start: The starting number (inclusive)
        end: The ending number (inclusive)
        
    Returns:
        A set of all prime numbers in the range [start, end]
    """
    primes = []
    for num in range(start, end + 1):
        if is_prime(num):
            primes.append(num)
    
    return set(primes)


def find_primes_in_range(start: int, end: int) -> list:
    """
    Return a sorted list of all prime numbers in the range [start, end].
    
    Args:
        start: The starting number (inclusive)
        end: The ending number (inclusive)
        
    Returns:
        A sorted list of all prime numbers in the range [start, end]
    """
    primes = is_prime_range(start, end)
    return list(primes)


if __name__ == "__main__":
    # Test 1: Find prime numbers from 2 to 40
    print("Prime numbers between 2 and 40:")
    print(find_primes_in_range(2, 40))
    
    # Test 2: Is 7 a prime?
    print(f"\nIs 7 a prime? {is_prime(7)}")
    
    # Test 3: Is 1 a prime?
    print(f"Is 1 a prime? {is_prime(1)}")
    
    # Test 4: Find primes between 0 and 100
    print(f"\nPrime numbers between 0 and 100:")
    print(find_primes_in_range(0, 100))
