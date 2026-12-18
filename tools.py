from storage import load_data, save_data


def success(**data):
    return {"ok": True, "data": data}


def failure(code, message):
    return {"ok": False, "error": {"code": code, "message": message}}


def find(records, record_id):
    return next((record for record in records if record["id"] == record_id), None)


def valid_text(value):
    return isinstance(value, str) and bool(value.strip())


def valid_amount(value):
    return type(value) is int and value >= 0


def search_attractions(region: str, category: str | None = None) -> dict:
    """지역과 선택 분류로 관광지 목록을 조회한다.

    category는 "실내" 또는 "야외"만 쓴다. 장소 이름·운영 시간·요금 같은 정보는
    이 도구에 없으므로 문서 검색 도구로 확인한다.
    """
    # TODO(Q1): 지역과 분류를 검사하고 일치하는 관광지 목록을 반환한다.
    if not valid_text(region):
        return failure("INVALID_INPUT", "지역을 입력해야 합니다.")

    target_region = region.strip()
    target_category = None

    if category is not None:
        if not valid_text(category) or category.strip() not in ("실내", "야외"):
            return failure("INVALID_INPUT", "분류는 '실내' 또는 '야외'만 가능합니다.")
        target_category = category.strip()

    data = load_data()
    results = [
        {
            "id": item["id"],
            "name": item["name"],
            "region": item["region"],
            "category": item["category"],
        }
        for item in data.get("attractions", [])
        if item.get("region") == target_region
        and (target_category is None or item.get("category") == target_category)
    ]

    return success(attractions=results)
    raise NotImplementedError("search_attractions 구현 필요")


def calculate_trip_cost(transport: int, lodging: int, food: int, activity: int) -> dict:
    """교통·숙박·식비·활동 비용을 원 단위로 합산한다."""
    # TODO(Q2): 각 금액을 검증하고 항목별 금액과 합계를 반환한다.
    amounts = {
        "transport": transport,
        "lodging": lodging,
        "food": food,
        "activity": activity,
    }

    # 1. 각 항목이 0 이상의 정수인지 검증
    for name, value in amounts.items():
        if not valid_amount(value):
            return failure("INVALID_INPUT", f"{name} 금액은 0 이상의 정수여야 합니다.")

    # 2. 항목별 금액과 총합계 반환
    total = transport + lodging + food + activity
    return success(
        transport=transport,
        lodging=lodging,
        food=food,
        activity=activity,
        total=total,
    )
    raise NotImplementedError("calculate_trip_cost 구현 필요")


def add_itinerary_item(trip_id: str, day: int, attraction_id: str) -> dict:
    """여행의 지정 일차에 관광지를 한 건 등록한다."""
    # TODO(Q3): 여행·관광지·일차·중복 여부를 검증한 뒤 한 건 저장한다.
    if not valid_text(trip_id) or not valid_text(attraction_id):
        return failure("INVALID_INPUT", "여행 ID와 관광지 ID를 입력해야 합니다.")

    if type(day) is not int:
        return failure("INVALID_INPUT", "일차는 정수여야 합니다.")

    trip_id = trip_id.strip()
    attraction_id = attraction_id.strip()

    data = load_data()
    trip = find(data.get("trips", []), trip_id)
    if not trip:
        return failure("NOT_FOUND", f"여행을 찾을 수 없습니다: {trip_id}")

    attraction = find(data.get("attractions", []), attraction_id)
    if not attraction:
        return failure("NOT_FOUND", f"관광지를 찾을 수 없습니다: {attraction_id}")

    if day < 1 or day > trip["days"]:
        return failure("INVALID_INPUT", f"일차는 1일부터 {trip['days']}일 사이여야 합니다.")

    itineraries = data.get("itineraries", [])
    is_duplicate = any(
        item["trip_id"] == trip_id
        and item["day"] == day
        and item["attraction_id"] == attraction_id
        for item in itineraries
    )
    if is_duplicate:
        return failure("DUPLICATE", "해당 일차에 이미 등록된 관광지입니다.")

    new_item = {
        "trip_id": trip_id,
        "day": day,
        "attraction_id": attraction_id,
    }
    itineraries.append(new_item)
    data["itineraries"] = itineraries
    save_data(data)

    return success(item=new_item)
    raise NotImplementedError("add_itinerary_item 구현 필요")


DOMAIN_TOOLS = (search_attractions, calculate_trip_cost, add_itinerary_item)
