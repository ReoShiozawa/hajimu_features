HAJIMU ?= ../../../jp/nihongo
PYTHON ?= python3
ifeq ($(OS),Windows_NT)
CPPFLAGS += -finput-charset=UTF-8 -fexec-charset=UTF-8
else
PICFLAGS := -fPIC
endif
CXXFLAGS ?= -O2 -Wall -Wextra -std=c++17
TARGET := hajimu_features.hjp
.PHONY: all test
all: $(TARGET)
$(TARGET): plugin.cpp $(wildcard *.hpp *.h) Makefile
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -I. $(PICFLAGS) -shared plugin.cpp $(LDFLAGS) $(LDLIBS) -o $@
test: all
	"$(PYTHON)" tests/regression.py "$(HAJIMU)"
