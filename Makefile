CXX = clang++
CXXFLAGS = -std=c++17 -O3 -Icpp/libs/onnxruntime/include
LDFLAGS = -Lcpp/libs/onnxruntime/lib -lonnxruntime -lpcap -Wl,-rpath,@executable_path/libs/onnxruntime/lib -Wl,-rpath,$(PWD)/cpp/libs/onnxruntime/lib

TARGET = cpp/engine
SRC = cpp/main.cpp

all: $(TARGET)

$(TARGET): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET)
