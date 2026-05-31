import time
import random

PAYMENT_STORE = {}


def retry_payment(payment_id):
    payment = PAYMENT_STORE.get(payment_id)

    if not payment:
        return {
            "success": False,
            "message": "Payment not found",
        }

    if payment["status"] == "SUCCESS":
        return {
            "success": True,
            "message": "Already processed",
        }

    for attempt in range(3):
        gateway_response = random.choice(
            ["SUCCESS", "FAILED"]
        )

        if gateway_response == "SUCCESS":
            payment["status"] = "SUCCESS"
            payment["retried_at"] = time.time()

            return {
                "success": True,
                "payment_id": payment_id,
            }

    return {
        "success": False,
        "message": "Retry limit exceeded",
    }


def process_payment(amount):
    payment_id = f"PAY-{int(time.time())}"

    payment = {
        "id": payment_id,
        "amount": amount,
        "status": "PENDING",
        "created_at": time.time(),
    }

    PAYMENT_STORE[payment_id] = payment

    gateway_response = random.choice(
        ["SUCCESS", "FAILED"]
    )

    payment["status"] = gateway_response

    return {
        "payment_id": payment_id,
        "status": gateway_response,
        "amount": amount,
    }