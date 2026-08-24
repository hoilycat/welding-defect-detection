# Gradle 프로젝트 인수인계 체크리스트

다른 PC에서 작업한 Gradle 프로젝트를 이 저장소로 옮길 때 아래 항목을 확인합니다.

## 가져올 파일

- `settings.gradle` or `settings.gradle.kts`
- Root `build.gradle` or `build.gradle.kts`
- `gradle.properties`가 있다면 함께 가져옵니다.
- `gradlew`
- `gradlew.bat`
- `gradle/wrapper/gradle-wrapper.properties`
- `gradle/wrapper/gradle-wrapper.jar`
- `app/`, `android/`, `WeldVisionApp/` 같은 앱 또는 모듈 폴더
- `app/src/main/` 아래의 소스 파일
- Android 프로젝트라면 `AndroidManifest.xml`

## 커밋하지 않을 파일

- `.gradle/`
- `build/`
- `app/build/`
- `.idea/` 폴더. 팀에서 공유하기로 정한 프로젝트 설정은 예외입니다.
- `local.properties`
- 생성된 APK/AAB 파일
- PC별 SDK 경로

## 파일을 옮긴 뒤 확인할 순서

1. `git status --short`를 실행해 소스와 설정 파일만 추가됐는지 확인합니다.
2. `gradlew.bat`를 포함한 Gradle Wrapper가 있는지 확인합니다.
3. `local.properties`가 실수로 복사되지 않았는지 확인합니다.
4. `gradlew.bat tasks` 또는 `gradlew.bat build`를 실행합니다.
5. Android SDK 경로는 로컬 설정에만 두고 Git에 포함하지 않습니다.
6. Gradle 프로젝트가 C++·Python WeldVision과 어떻게 연결되는지 문서에 기록합니다.

## 현재 상태

현재 저장소에는 Gradle 파일이 없습니다. 2026년 7월 21일 기준으로 확인할 수 있는 2단계 구현은 `phase2/`의 Python·Gradio 데모입니다.
