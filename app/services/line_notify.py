import httpx

from app.config import settings

LINE_NOTIFY_URL = "https://notify-api.line.me/api/notify"


async def send_notification(activity: str, confidence: float) -> bool:
    """
    透過 LINE Notify 發送預測結果
    回傳: 是否發送成功
    """
    if not settings.line_notify_token:
        print("LINE Notify token not set, skipping notification")
        return False

    message = f"\n活動辨識結果：{activity}\n信心度：{confidence * 100:.1f}%"

    headers = {"Authorization": f"Bearer {settings.line_notify_token}"}
    payload = {"message": message}

    async with httpx.AsyncClient() as client:
        response = await client.post(LINE_NOTIFY_URL, headers=headers, data=payload)

    if response.status_code == 200:
        print(f"LINE notification sent: {activity}")
        return True
    else:
        print(f"LINE notification failed: {response.status_code} {response.text}")
        return False
