import csv
import hashlib
import hmac
import io
import math
import os
import secrets
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Dict, List, Optional
from urllib.parse import quote_plus, unquote_plus

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pymongo import MongoClient, ASCENDING

load_dotenv()

def normalize_mongo_uri(raw_uri: str) -> str:
    uri = raw_uri.strip()
    for scheme in ("mongodb+srv://", "mongodb://"):
        if uri.startswith(scheme):
            rest = uri[len(scheme):]
            if "@" in rest and ":" in rest.rsplit("@", 1)[0]:
                creds, host_part = rest.rsplit("@", 1)
                user, pwd = creds.split(":", 1)
                escaped_user = quote_plus(unquote_plus(user))
                escaped_pwd = quote_plus(unquote_plus(pwd))
                return f"{scheme}{escaped_user}:{escaped_pwd}@{host_part}"
            break
    return uri


MONGODB_URI = normalize_mongo_uri(os.getenv("MONGODB_URI", "mongodb://localhost:27017"))
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "attendify")

client: Optional[MongoClient] = None
db = None


def get_db():
    global client, db
    if db is None:
        client = MongoClient(MONGODB_URI, serverSelectionTimeoutMS=10000)
        db = client[MONGODB_DB_NAME]
    return db


def ensure_indexes_and_classrooms():
    database = get_db()
    database.users.create_index([("uid", ASCENDING)], unique=True)
    database.courses.create_index([("courseId", ASCENDING)], unique=True)
    database.sessions.create_index([("sessionId", ASCENDING)], unique=True)
    database.classrooms.create_index([("roomId", ASCENDING)], unique=True)
    database.semester_reports.create_index([("courseId", ASCENDING)], unique=True)

    if database.classrooms.count_documents({}) == 0:
        database.classrooms.insert_many([
            {"roomId": "ROOM_204", "roomName": "Room 204", "latitude": 28.613939, "longitude": 77.209021, "radiusMeters": 25.0},
            {"roomId": "LAB_2", "roomName": "Lab 2", "latitude": 28.613939, "longitude": 77.209021, "radiusMeters": 25.0},
            {"roomId": "ROOM_205", "roomName": "Room 205", "latitude": 28.614100, "longitude": 77.209200, "radiusMeters": 25.0},
            {"roomId": "ROOM_102", "roomName": "Room 102", "latitude": 28.613800, "longitude": 77.208800, "radiusMeters": 25.0},
        ])


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        ensure_indexes_and_classrooms()
        print(f"[Attendify] Connected to MongoDB at {MONGODB_URI} (db={MONGODB_DB_NAME})")
    except Exception as exc:
        print(f"[Attendify] Warning: MongoDB connection check failed on startup: {exc}")
    yield
    if client is not None:
        client.close()


app = FastAPI(title="Attendify API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Password Hashing ---

def hash_password(password: str, salt: Optional[str] = None) -> str:
    salt_hex = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 100_000)
    return f"{salt_hex}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt_hex, expected_hex = stored_hash.split("$", 1)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt_hex.encode("utf-8"), 100_000)
    return hmac.compare_digest(dk.hex(), expected_hex)


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    earth_radius = 6371000.0
    d_lat = math.radians(lat2 - lat1)
    d_lon = math.radians(lon2 - lon1)
    a = (
        math.sin(d_lat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(d_lon / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return earth_radius * c


def year_label(year: int) -> str:
    return {1: "1st Year", 2: "2nd Year", 3: "3rd Year", 4: "4th Year"}.get(year, f"Year {year}")


def sanitize_user(doc: dict) -> dict:
    return {
        "uid": doc["uid"],
        "password": "",  # Never send password hash to Android client
        "name": doc["name"],
        "role": doc["role"],
        "department": doc["department"],
        "year": doc.get("year", 0),
        "enrolledCourseIds": doc.get("enrolledCourseIds", []),
    }


# --- Request Schemas ---

class RegisterRequest(BaseModel):
    uid: str
    password: str
    name: str
    role: str  # "STUDENT" or "FACULTY"
    department: str
    year: int = 1


class LoginRequest(BaseModel):
    uid: str
    password: str
    role: Optional[str] = None


class CreateCourseRequest(BaseModel):
    courseId: str
    courseName: str
    department: str
    year: int
    facultyId: str
    facultyName: str
    defaultRoom: str = "Room 204"


class EnrollRequest(BaseModel):
    studentUid: str
    studentName: Optional[str] = None


class StartSessionRequest(BaseModel):
    courseId: str
    roomName: Optional[str] = None
    centerLatitude: Optional[float] = None
    centerLongitude: Optional[float] = None


class MarkAttendanceRequest(BaseModel):
    studentUid: str
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    isMockLocation: bool = False


class CalibrateClassroomRequest(BaseModel):
    latitude: float
    longitude: float
    radiusMeters: float = 25.0


# --- Health ---

@app.api_route("/", methods=["GET", "HEAD"])
def root():
    return {"status": "ok", "service": "Attendify API"}


@app.get("/health")
def health():
    try:
        database = get_db()
        database.command("ping")
        return {"status": "ok", "database": MONGODB_DB_NAME}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"MongoDB unreachable: {exc}")


# --- Auth Endpoints ---

def validate_password_strength(password: str) -> Optional[str]:
    if len(password) < 8:
        return "Password must be at least 8 characters long."
    if not any(c.isupper() for c in password):
        return "Password must contain at least 1 uppercase letter (A-Z)."
    if not any(c.islower() for c in password):
        return "Password must contain at least 1 lowercase letter (a-z)."
    if not any(c.isdigit() for c in password):
        return "Password must contain at least 1 number (0-9)."
    if not any(not c.isalnum() and not c.isspace() for c in password):
        return "Password must contain at least 1 special symbol (e.g. @, #, $, !)."
    return None


@app.post("/auth/register")
def register(req: RegisterRequest):
    database = get_db()
    uid = req.uid.strip().upper()
    role = req.role.strip().upper()
    if not uid or not req.name.strip():
        raise HTTPException(status_code=400, detail="ID and Full Name are required.")
    pwd_error = validate_password_strength(req.password)
    if pwd_error:
        raise HTTPException(status_code=400, detail=pwd_error)
    if role not in ("STUDENT", "FACULTY"):
        raise HTTPException(status_code=400, detail="Role must be STUDENT or FACULTY.")

    if database.users.find_one({"uid": uid}):
        raise HTTPException(status_code=409, detail=f"ID '{uid}' is already registered. Please Sign In.")

    user_doc = {
        "uid": uid,
        "passwordHash": hash_password(req.password),
        "name": req.name.strip(),
        "role": role,
        "department": req.department.strip(),
        "year": req.year if role == "STUDENT" else 0,
        "enrolledCourseIds": [],
        "createdAt": datetime.utcnow().isoformat(),
    }
    database.users.insert_one(user_doc)
    return sanitize_user(user_doc)


@app.post("/auth/login")
def login(req: LoginRequest):
    database = get_db()
    uid = req.uid.strip().upper()
    user_doc = database.users.find_one({"uid": uid})
    if not user_doc:
        raise HTTPException(status_code=404, detail=f"Account '{uid}' not found. Please Create Password first.")

    if req.role and user_doc["role"] != req.role.upper():
        raise HTTPException(status_code=403, detail=f"ID '{uid}' belongs to a {user_doc['role']} account.")

    if not verify_password(req.password, user_doc.get("passwordHash", "")):
        raise HTTPException(status_code=401, detail=f"Incorrect password for '{uid}'.")

    return sanitize_user(user_doc)


# --- Faculty Directory & Users ---

@app.get("/faculty")
def list_faculty():
    database = get_db()
    faculty_docs = list(database.users.find({"role": "FACULTY"}, {"_id": 0, "passwordHash": 0}))
    return [sanitize_user(doc) for doc in faculty_docs]


@app.get("/users")
def list_users():
    database = get_db()
    docs = list(database.users.find({}, {"_id": 0, "passwordHash": 0}))
    return [sanitize_user(doc) for doc in docs]


# --- Courses & Enrollment ---

@app.get("/courses/student/{student_uid}")
def get_student_courses(student_uid: str):
    database = get_db()
    uid = student_uid.strip().upper()
    docs = list(database.courses.find({"enrolledStudentUids": uid}, {"_id": 0}))
    return docs


@app.get("/courses/faculty/{faculty_id}")
def get_faculty_courses(faculty_id: str):
    database = get_db()
    fid = faculty_id.strip().upper()
    docs = list(database.courses.find({"facultyId": fid}, {"_id": 0}))
    return docs


@app.get("/courses/available")
def find_available_courses(
    studentUid: str = Query(...),
    employeeCode: str = Query(""),
    department: str = Query("ALL"),
):
    database = get_db()
    uid = studentUid.strip().upper()
    student = database.users.find_one({"uid": uid})
    if not student:
        raise HTTPException(status_code=404, detail="Student account not found.")

    query: dict = {"year": student["year"]}
    emp = employeeCode.strip().upper()
    if emp:
        query["facultyId"] = {"$regex": emp, "$options": "i"}
    elif department and department.upper() != "ALL":
        query["department"] = department.upper()

    return list(database.courses.find(query, {"_id": 0}))


@app.post("/courses")
def create_course(req: CreateCourseRequest):
    database = get_db()
    cid = req.courseId.strip().upper()
    fid = req.facultyId.strip().upper()
    if not cid or not req.courseName.strip():
        raise HTTPException(status_code=400, detail="Course Code and Subject Name are required.")
    if database.courses.find_one({"courseId": cid}):
        raise HTTPException(status_code=409, detail=f"Course '{cid}' already exists.")

    doc = {
        "courseId": cid,
        "courseName": req.courseName.strip(),
        "department": req.department.strip(),
        "year": req.year,
        "facultyId": fid,
        "facultyName": req.facultyName.strip(),
        "defaultRoom": req.defaultRoom.strip() or "Room 204",
        "enrolledStudentUids": [],
        "schedule": [],
    }
    database.courses.insert_one(doc)
    database.users.update_one({"uid": fid}, {"$addToSet": {"enrolledCourseIds": cid}})
    doc.pop("_id", None)
    return doc


@app.post("/courses/{course_id}/enroll")
def enroll_student(course_id: str, req: EnrollRequest):
    database = get_db()
    cid = course_id.strip().upper()
    suid = req.studentUid.strip().upper()
    if not suid:
        raise HTTPException(status_code=400, detail="Student UID cannot be empty.")

    course = database.courses.find_one({"courseId": cid})
    if not course:
        raise HTTPException(status_code=404, detail=f"Course '{cid}' not found.")

    existing_user = database.users.find_one({"uid": suid})
    if existing_user:
        database.users.update_one({"uid": suid}, {"$addToSet": {"enrolledCourseIds": cid}})
    elif req.studentName and req.studentName.strip():
        # Faculty pre-enrolled a student UID; create student record with initial password = UID so they can sign in or reset
        database.users.insert_one({
            "uid": suid,
            "passwordHash": hash_password(suid),
            "name": req.studentName.strip(),
            "role": "STUDENT",
            "department": course["department"],
            "year": course["year"],
            "enrolledCourseIds": [cid],
            "createdAt": datetime.utcnow().isoformat(),
        })

    database.courses.update_one({"courseId": cid}, {"$addToSet": {"enrolledStudentUids": suid}})
    database.sessions.update_many(
        {"courseId": cid, "status": "ACTIVE"},
        {"$addToSet": {"enrolledStudentUids": suid}},
    )

    updated = database.courses.find_one({"courseId": cid}, {"_id": 0})
    return updated


@app.delete("/courses/{course_id}/enroll/{student_uid}")
def remove_student(course_id: str, student_uid: str):
    database = get_db()
    cid = course_id.strip().upper()
    suid = student_uid.strip().upper()
    database.courses.update_one({"courseId": cid}, {"$pull": {"enrolledStudentUids": suid}})
    database.users.update_one({"uid": suid}, {"$pull": {"enrolledCourseIds": cid}})
    updated = database.courses.find_one({"courseId": cid}, {"_id": 0})
    if not updated:
        raise HTTPException(status_code=404, detail="Course not found.")
    return updated


# --- Sessions & Attendance ---

@app.post("/sessions/start")
def start_session(req: StartSessionRequest):
    database = get_db()
    cid = req.courseId.strip().upper()
    course = database.courses.find_one({"courseId": cid})
    if not course:
        raise HTTPException(status_code=404, detail=f"Course '{cid}' not found.")

    existing_active = database.sessions.find_one({"courseId": cid, "status": "ACTIVE"}, {"_id": 0})
    if existing_active:
        return existing_active

    room_name = req.roomName or course.get("defaultRoom", "Room 204")
    classroom = database.classrooms.find_one({"roomName": {"$regex": f"^{room_name}$", "$options": "i"}})
    if not classroom:
        classroom = database.classrooms.find_one({}) or {"latitude": 28.613939, "longitude": 77.209021, "radiusMeters": 25.0}

    center_lat = req.centerLatitude if req.centerLatitude is not None else classroom["latitude"]
    center_lon = req.centerLongitude if req.centerLongitude is not None else classroom["longitude"]
    radius = float(classroom.get("radiusMeters", 25.0))

    now = datetime.now()
    session_id = f"SESS_{secrets.randbelow(9000) + 1000}"
    while database.sessions.find_one({"sessionId": session_id}):
        session_id = f"SESS_{secrets.randbelow(9000) + 1000}"

    session_doc = {
        "sessionId": session_id,
        "courseId": course["courseId"],
        "courseName": course["courseName"],
        "department": course["department"],
        "year": course["year"],
        "facultyId": course["facultyId"],
        "facultyName": course["facultyName"],
        "date": now.strftime("%Y-%m-%d"),
        "startedAtTime": now.strftime("%I:%M %p"),
        "room": room_name,
        "status": "ACTIVE",
        "enrolledStudentUids": course.get("enrolledStudentUids", []),
        "presentStudentUids": [],
        "centerLatitude": center_lat,
        "centerLongitude": center_lon,
        "geofenceRadiusMeters": radius,
        "excelReportPath": None,
    }
    database.sessions.insert_one(session_doc)
    session_doc.pop("_id", None)
    return session_doc


@app.get("/sessions/active/student/{student_uid}")
def get_active_sessions_for_student(student_uid: str):
    database = get_db()
    uid = student_uid.strip().upper()
    courses = list(database.courses.find({"enrolledStudentUids": uid}, {"courseId": 1, "_id": 0}))
    course_ids = [c["courseId"] for c in courses]
    if not course_ids:
        return []
    return list(database.sessions.find({"courseId": {"$in": course_ids}, "status": "ACTIVE"}, {"_id": 0}))


@app.get("/sessions/faculty/{faculty_id}")
def get_sessions_for_faculty(faculty_id: str):
    database = get_db()
    fid = faculty_id.strip().upper()
    return list(database.sessions.find({"facultyId": fid}, {"_id": 0}).sort("date", -1))


@app.get("/sessions/{session_id}/records")
def get_session_records(session_id: str):
    database = get_db()
    return list(database.attendance_records.find({"sessionId": session_id}, {"_id": 0}))


@app.post("/sessions/{session_id}/mark")
def mark_attendance(session_id: str, req: MarkAttendanceRequest):
    database = get_db()
    suid = req.studentUid.strip().upper()
    session = database.sessions.find_one({"sessionId": session_id})
    if not session:
        raise HTTPException(status_code=404, detail="Attendance session not found.")
    if session["status"] != "ACTIVE":
        raise HTTPException(status_code=400, detail="This attendance session has already been closed by the faculty.")

    existing = database.attendance_records.find_one(
        {"sessionId": session_id, "studentUid": suid, "status": "VERIFIED", "mark": "P"},
        {"_id": 0},
    )
    if existing:
        return existing

    student = database.users.find_one({"uid": suid})
    student_name = student["name"] if student else f"Student ({suid})"
    now_str = datetime.now().strftime("%I:%M %p")

    if req.latitude is None or req.longitude is None:
        raise HTTPException(status_code=400, detail="GPS location is required to verify 25-meter classroom radius.")

    if req.isMockLocation:
        rejected_doc = {
            "recordId": f"rej_{secrets.token_hex(4)}",
            "studentUid": suid,
            "studentName": student_name,
            "sessionId": session_id,
            "courseId": session["courseId"],
            "courseName": session["courseName"],
            "date": session["date"],
            "timestamp": now_str,
            "mark": "A",
            "status": "REJECTED",
            "distanceMeters": 0.0,
            "failureReason": "Proxy blocked: Mock GPS location provider detected.",
        }
        database.attendance_records.insert_one(rejected_doc)
        raise HTTPException(status_code=403, detail=rejected_doc["failureReason"])

    distance = haversine_meters(
        req.latitude,
        req.longitude,
        session["centerLatitude"],
        session["centerLongitude"],
    )
    max_radius = float(session.get("geofenceRadiusMeters", 25.0))

    if distance > max_radius:
        reason = f"Outside classroom radius: You are {distance:.1f}m away (Max allowed: {int(max_radius)}m)."
        rejected_doc = {
            "recordId": f"rej_{secrets.token_hex(4)}",
            "studentUid": suid,
            "studentName": student_name,
            "sessionId": session_id,
            "courseId": session["courseId"],
            "courseName": session["courseName"],
            "date": session["date"],
            "timestamp": now_str,
            "mark": "A",
            "status": "REJECTED",
            "distanceMeters": round(distance, 2),
            "failureReason": reason,
        }
        database.attendance_records.insert_one(rejected_doc)
        raise HTTPException(status_code=403, detail=reason)

    verified_doc = {
        "recordId": f"rec_{secrets.token_hex(4)}",
        "studentUid": suid,
        "studentName": student_name,
        "sessionId": session_id,
        "courseId": session["courseId"],
        "courseName": session["courseName"],
        "date": session["date"],
        "timestamp": now_str,
        "mark": "P",
        "status": "VERIFIED",
        "distanceMeters": round(distance, 2),
        "failureReason": None,
    }
    database.attendance_records.insert_one(verified_doc)
    database.sessions.update_one(
        {"sessionId": session_id},
        {"$addToSet": {"presentStudentUids": suid, "enrolledStudentUids": suid}},
    )
    verified_doc.pop("_id", None)
    return verified_doc


@app.post("/sessions/{session_id}/close")
def close_session_and_update_excel(session_id: str):
    database = get_db()
    session = database.sessions.find_one({"sessionId": session_id})
    if not session:
        raise HTTPException(status_code=404, detail="Session not found.")

    cid = session["courseId"]
    course = database.courses.find_one({"courseId": cid}) or {
        "courseId": cid,
        "courseName": session["courseName"],
        "department": session["department"],
        "year": session["year"],
        "facultyId": session["facultyId"],
        "facultyName": session["facultyName"],
        "enrolledStudentUids": session.get("enrolledStudentUids", []),
    }

    session_records = list(database.attendance_records.find({"sessionId": session_id}))
    present_uids = {
        r["studentUid"].upper()
        for r in session_records
        if r.get("status") == "VERIFIED" and r.get("mark") == "P"
    }

    now_str = datetime.now().strftime("%I:%M %p")
    enrolled_uids = sorted(set([u.upper() for u in course.get("enrolledStudentUids", [])] + list(present_uids)))

    for uid in enrolled_uids:
        if uid not in present_uids:
            already_abs = database.attendance_records.find_one(
                {"sessionId": session_id, "studentUid": uid, "status": "VERIFIED", "mark": "A"}
            )
            if not already_abs:
                user_doc = database.users.find_one({"uid": uid})
                database.attendance_records.insert_one({
                    "recordId": f"abs_{session_id}_{uid}",
                    "studentUid": uid,
                    "studentName": user_doc["name"] if user_doc else f"Student ({uid})",
                    "sessionId": session_id,
                    "courseId": cid,
                    "courseName": course["courseName"],
                    "date": session["date"],
                    "timestamp": now_str,
                    "mark": "A",
                    "status": "VERIFIED",
                    "distanceMeters": 0.0,
                    "failureReason": None,
                })

    database.sessions.update_one({"sessionId": session_id}, {"$set": {"status": "COMPLETED"}})

    # Rebuild the SINGLE master semester report for this course across all completed dates
    completed_sessions = list(database.sessions.find({"courseId": cid, "status": "COMPLETED"}))
    all_dates = sorted({s["date"] for s in completed_sessions})

    all_course_records = list(database.attendance_records.find({"courseId": cid, "status": "VERIFIED"}))
    present_pairs = {(r["studentUid"].upper(), r["date"]) for r in all_course_records if r.get("mark") == "P"}
    all_uids = sorted(set(enrolled_uids + [r["studentUid"].upper() for r in all_course_records]))

    rows = []
    for uid in all_uids:
        user_doc = database.users.find_one({"uid": uid})
        rec_name = next((r["studentName"] for r in all_course_records if r["studentUid"].upper() == uid), None)
        marks_by_date: Dict[str, str] = {}
        p_count = 0
        for d in all_dates:
            mark = "P" if (uid, d) in present_pairs else "A"
            if mark == "P":
                p_count += 1
            marks_by_date[d] = mark
        rows.append({
            "studentUid": uid,
            "studentName": user_doc["name"] if user_doc else (rec_name or f"Student ({uid})"),
            "marksByDate": marks_by_date,
            "totalPresent": p_count,
            "totalClasses": len(all_dates),
        })

    safe_course = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in cid)
    file_name = f"Attendance_{safe_course}_Semester.csv"
    last_updated = all_dates[-1] if all_dates else session["date"]

    report_doc = {
        "reportId": f"SEM_REP_{cid}",
        "courseId": cid,
        "courseName": course["courseName"],
        "department": course["department"],
        "year": course["year"],
        "facultyId": course["facultyId"],
        "facultyName": course["facultyName"],
        "lastUpdatedDate": last_updated,
        "fileName": file_name,
        "filePath": "",
        "dates": all_dates,
        "rows": rows,
    }

    database.semester_reports.replace_one({"courseId": cid}, report_doc, upsert=True)
    report_doc.pop("_id", None)
    return report_doc


@app.get("/reports/faculty/{faculty_id}")
def get_faculty_reports(faculty_id: str):
    database = get_db()
    fid = faculty_id.strip().upper()
    return list(database.semester_reports.find({"facultyId": fid}, {"_id": 0}))


@app.get("/reports/{course_id}/csv")
def download_semester_csv(course_id: str):
    database = get_db()
    cid = course_id.strip().upper()
    report = database.semester_reports.find_one({"courseId": cid}, {"_id": 0})
    if not report:
        raise HTTPException(status_code=404, detail="Semester report not found for this class.")

    buf = io.StringIO()
    buf.write("\ufeff")
    writer = csv.writer(buf)
    writer.writerow(["ATTENDIFY SEMESTER ATTENDANCE MASTER SHEET"])
    writer.writerow(["Course ID", report["courseId"]])
    writer.writerow(["Course Name", report["courseName"]])
    writer.writerow(["Department", report["department"]])
    writer.writerow(["Year", year_label(report["year"])])
    writer.writerow(["Faculty ID", report["facultyId"]])
    writer.writerow(["Faculty Name", report["facultyName"]])
    writer.writerow(["Last Updated", report["lastUpdatedDate"]])
    writer.writerow([])

    dates = report.get("dates", [])
    writer.writerow(["Student UID", "Student Name", *dates, "Total Present", "Total Classes", "Attendance %"])
    for row in report.get("rows", []):
        marks = [row.get("marksByDate", {}).get(d, "A") for d in dates]
        total_p = row.get("totalPresent", 0)
        total_c = row.get("totalClasses", 0)
        pct = f"{(total_p / total_c * 100.0):.1f}%" if total_c > 0 else "0.0%"
        writer.writerow([row["studentUid"], row["studentName"], *marks, total_p, total_c, pct])

    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{report["fileName"]}"'},
    )


# --- Student Attendance Summary ---

@app.get("/student/{student_uid}/summary")
def get_student_summary(student_uid: str):
    database = get_db()
    suid = student_uid.strip().upper()
    courses = list(database.courses.find({"enrolledStudentUids": suid}, {"_id": 0}))
    completed_sessions = list(database.sessions.find({"status": "COMPLETED"}, {"_id": 0}))
    records = list(database.attendance_records.find({"studentUid": suid, "status": "VERIFIED"}, {"_id": 0}))

    summaries = []
    for course in courses:
        cid = course["courseId"]
        c_sessions = [s for s in completed_sessions if s["courseId"] == cid]
        c_records = [r for r in records if r["courseId"] == cid]
        total_held = max(len(c_sessions), len(c_records))
        attended = sum(1 for r in c_records if r.get("mark") == "P")
        calendar = [
            {
                "date": r["date"],
                "isPresent": r.get("mark") == "P",
                "time": r.get("timestamp"),
                "room": course.get("defaultRoom", "Room 204"),
            }
            for r in c_records
        ]
        summaries.append({
            "courseId": cid,
            "courseName": course["courseName"],
            "facultyId": course["facultyId"],
            "facultyName": course["facultyName"],
            "department": course["department"],
            "year": course["year"],
            "attendedCount": attended,
            "totalHeld": total_held,
            "calendarRecords": calendar,
        })
    return summaries


# --- Classrooms ---

@app.get("/classrooms")
def get_classrooms():
    database = get_db()
    return list(database.classrooms.find({}, {"_id": 0}))


@app.put("/classrooms/{room_id}")
def calibrate_classroom(room_id: str, req: CalibrateClassroomRequest):
    database = get_db()
    result = database.classrooms.update_one(
        {"roomId": room_id},
        {"$set": {"latitude": req.latitude, "longitude": req.longitude, "radiusMeters": req.radiusMeters}},
    )
    if result.matched_count == 0:
        raise HTTPException(status_code=404, detail="Classroom not found.")

    room = database.classrooms.find_one({"roomId": room_id}, {"_id": 0})
    database.sessions.update_many(
        {"status": "ACTIVE", "room": room["roomName"]},
        {"$set": {"centerLatitude": req.latitude, "centerLongitude": req.longitude, "geofenceRadiusMeters": req.radiusMeters}},
    )
    return room
