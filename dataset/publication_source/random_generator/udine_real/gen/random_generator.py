#!/usr/local/bin/python2
# -*- coding: utf-8 -*-
# $Id: udineGenUtils2.py 14 2010-02-05 04:05:12Z leo.monash.uni $
# Copyright 2010, the Regents of the University of Arizona
# You may use this file under the terms of the LGPL.
# Written by Leo Lopes 
# from the original generator written by Jakub Mareček
#
"""You can get the code, as well as information on which papers to cite
if you use this code, at http://code.google.com/p/udinettgen

To run, make sure that combinedITC07graphs.pickle is in the same
directory, and run 'python udinettgen2.py 100 70' where 
100 is the number of events (lectures acrosss courses) and
70 is the occupancy (rooms*periods - lectures)
There is also an example of how to use the classes in your own code
at the bottom of this file, along with a comprehensive unit test if
you have a bash shell available.
"""
# removed unavailability constraint generation for ~ half a day
# removed `one-day events`

import math, string, glob
import sys
from math import ceil
from datetime import datetime
from random import seed, random, choice, randrange, getstate, setstate, randint, uniform, sample
from optparse import OptionParser
parser = OptionParser()

real_world_avg = {
        "n_rooms" : "?",
        "n_courses" : "?",
        "lectures" : 414,
        "days": 5.11,
        "periods_per_day": 6.72,
        "min_lects_per_course": 1.85,
        "max_lects_per_course": 6.48,
        "teachers": 102.28,
        "min_courses_per_teacher": 1.00,
        "max_courses_per_teacher": 4.61,
        "curricula": 363.82,
        "min_courses_per_curriculum": 1.62,
        "max_courses_per_curriculum": 8.56,
        "min_room_size": 23.30,
        "max_room_size": 367.16,
        "constraints": 1491.59,
        }

def help_str(dest, help):
    return help + ' (real world avg: '+ str(real_world_avg[dest])+ ')'

parser.add_option("--out", dest = "out", 
        type = "string", 
        help = "output file name")
parser.add_option("--name", dest = "name", 
        type = "string", 
        help = "instances id")
parser.add_option("--n_courses", dest = "n_courses", 
        type = "int", 
        help = help_str("n_courses", "")) 
parser.add_option("--lectures", dest = "lectures", 
        type = "int", 
        help = help_str("lectures", "")) 
parser.add_option("--n_rooms", dest = "n_rooms", 
        type = "int", 
        help = help_str("n_rooms", "")) 
parser.add_option("--days", dest = "days", 
        type = "int", 
        help = help_str("days", "days per week")) # 5.11
parser.add_option("--periods", dest = "periods_per_day", 
        type = "int", 
        help = help_str("periods_per_day", "periods per day")) # 6.72
parser.add_option("--min_lects_per_course", dest = "min_lects_per_course", 
        type = "int", 
        help = help_str("min_lects_per_course","min lectures per course (soft)")) # 1.85
parser.add_option("--max_lects_per_course", dest = "max_lects_per_course", 
        type = "int", 
        help = help_str("max_lects_per_course", "max lectures per course (hard)")) # 6.48,
parser.add_option("--teachers", dest = "teachers", 
        type = "int",  
        help = help_str("teachers", "number of teachers")) # 102.28
parser.add_option("--min_courses_per_teacher", dest = "min_courses_per_teacher", 
        type = "int",  
        help = help_str("min_courses_per_teacher", "min courses per teachers")) # 1.00
parser.add_option("--max_courses_per_teacher", dest = "max_courses_per_teacher", 
        type = "int",  
        help = help_str("max_courses_per_teacher", "max courses per teachers")) # 4.61
parser.add_option("--curricula", dest = "curricula", 
        type = "int",  
        help = help_str("curricula", "number of curricula")) # 363.82
parser.add_option("--min_courses_per_curriculum", dest = "min_courses_per_curriculum", type = "int",  help = help_str("min_courses_per_curriculum", "max courses per curriculum")) # 1.62
parser.add_option("--max_courses_per_curriculum", dest = "max_courses_per_curriculum", type = "int", help = help_str("max_courses_per_curriculum", "max courses per curriculum")) # 8.56
parser.add_option("--min_room_size", dest = "min_room_size", type = "int", help = help_str("min_room_size", "max room size")) # 23.30
parser.add_option("--max_room_size", dest = "max_room_size", type = "int", help = help_str("max_room_size", "max room size")) # 367.16
parser.add_option("--constraints", dest = "constraints", type = "int",
        help = help_str("constraints", "number of unavailability constraints")) # 1491.59
parser.add_option("--gen-ctt", dest = "gen_ctt", action="store_true", default=False,
        help = "generate the old ctt format instead of the new ectt fmt.")
parser.add_option("--seed", dest = "seed", type = "int",
        help = "random seed")


def usage(): 
  parser.print_help()
  sys.exit(-1)

class TimetablingInstance:
  "A class storing properties of a (randomly generated) instance of a course timetabling problem"
 
  @staticmethod
  def from_argv():
    (opts, args) = parser.parse_args()
    for x in dir(opts):
        if not x.startswith("_") and not x == "seed" and getattr(opts, x) == None:
            usage()
    return TimetablingInstance(opts)

  def __init__(self, opts):
    if opts.seed:
        seed(opts.seed)
    self.opts = opts
    self.intRoomSizes = []
    self.intCourseIds = []
    if self.opts.min_lects_per_course < 1:
        print("min_lects_per_course must be greater than 0")
        self.opts.min_lects_per_course = 1

  def genRooms(self):
    outRooms = []
    outRooms.append("\nROOMS:\n")
    distinct = []
    while len(distinct) < self.opts.n_rooms:
      newSize = randrange(self.opts.min_room_size, self.opts.max_room_size)
      distinct.append(newSize)
    distinct.sort()
    complete = distinct[:]
    complete.sort()
    self.intRoomSizes = complete[:] # used later to match with class sizes.
    for room, capacity in zip(range(self.opts.n_rooms), complete):
      if self.opts.gen_ctt:
        outRooms.append("R%02i %i\n" % (room + 1, capacity))
      else:
        outRooms.append("R%02i %i 0\n" % (room + 1, capacity))
    return outRooms

  def genCourses(self):
    outCourses = []
    outCourses.append("\nCOURSES:\n")
    eventsCounts = []
    minDaysSpecs = []
    taughtEvents = 0
    course = []
    left_lects = self.opts.lectures - self.opts.n_courses
    self.courses = []
    for i in range(self.opts.n_courses):
      lects = 1 + min(randrange(
        (self.opts.min_lects_per_course - 1), 
        self.opts.max_lects_per_course),
        max(left_lects, 0)
      )
      max_mindays = min(lects, self.opts.days) + 1
      self.courses.append({
          "id": "Course%03i" % i,
          "lects": lects,
          "min_days": randrange(1, max_mindays)
      })
      left_lects -= (lects - 1)

    taught = self.opts.min_courses_per_teacher * range(self.opts.teachers)
    teachers = set(range(self.opts.teachers))
    while len(taught) < self.opts.n_courses:
      teacher = teachers.pop()
      for i in range(max(self.opts.max_courses_per_teacher - self.opts.min_courses_per_teacher, len(taught) - self.opts.n_courses)):
        taught.append(teacher)
    # How course sizes are generated determines the number of 1-room events. Handle 1-room events seperately.
    students = []
    minStu,maxStu = int(self.opts.min_room_size/2),self.intRoomSizes[-1]
    if len(self.intRoomSizes) > 1: maxStu = self.intRoomSizes[-2]
    coursesToGenerate = self.opts.n_courses
    students.extend([randrange(minStu, maxStu) for j in range(coursesToGenerate)])
    for course, teacher, capacity in zip(self.courses, taught, students):
      self.intCourseIds.append(course["id"])
      # keep track of enrollment to use for sampling curricula later.
      if self.opts.gen_ctt:
        outCourses.append("%s t%02i %i %i %i\n" % (course["id"], teacher, course["lects"], course["min_days"], capacity))
      else:
        outCourses.append("%s t%02i %i %i %i 0\n" % (course["id"], teacher, course["lects"], course["min_days"], capacity))
    return outCourses

  def genConst(self):
    outUnavail = []
    outUnavail.append("\nUNAVAILABILITY_CONSTRAINTS:\n")
    unavail = set()
    while len(unavail) < self.opts.constraints:
      course = choice(self.intCourseIds)
      day = randrange(0, self.opts.days)
      period = randrange(0, self.opts.periods_per_day)
      unavail.add((course, day, period))
      #unavail = sorted(list(set(unavail))) # May result in the number of constraints being cut, so...
                                           # ... update the number of constraints.

    for course, day, period in unavail:
      outUnavail.append("%s %i %i\n" % (course, day, period))

 
    if not self.opts.gen_ctt:
      outUnavail.append("\nROOM_CONSTRAINTS:\n")
    return outUnavail

  def genCurricula(self):
    outCurr = []
    outCurr.append("\nCURRICULA:\n")
    curr = []
    for i in range(self.opts.curricula):
      nCourses = randrange(self.opts.min_courses_per_curriculum,self.opts.max_courses_per_curriculum+1)
      courses = sample(self.courses, nCourses)
      curr.append((i, courses))
    self.opts.curricula = len(curr)  
    for currid, courses in curr:
      courses = sorted(list(courses))
      outCurr.append("Curr%003i %i %s\n" % (currid+1, len(courses), string.join([c["id"] for c in courses], " ")))
    return outCurr

  def genHeader(self):
    outHeader = []
    outHeader.append("Name: %s\n" % self.opts.name)
    outHeader.append("Courses: %i\n" % self.opts.n_courses)
    outHeader.append("Rooms: %i\n" % self.opts.n_rooms)
    outHeader.append("Days: %i\n" % self.opts.days)
    outHeader.append("Periods_per_day: %i\n" % self.opts.periods_per_day)
    outHeader.append("Curricula: %i\n" % self.opts.curricula)
    if self.opts.gen_ctt:  
      outHeader.append("Constraints: %i\n" % self.opts.constraints)
    else:  
      outHeader.append("Min_Max_Daily_Lectures: 0 %i\n" % self.opts.periods_per_day)
      outHeader.append("UnavailabilityConstraints: %i\n" % self.opts.constraints)
      outHeader.append("RoomConstraints: 0\n")
    return outHeader

  def genInstanceDef(self):
    rooms = self.genRooms()
    courses = self.genCourses()
    curr = self.genCurricula()
    const = self.genConst()
    header = self.genHeader()
    return header + courses + rooms + curr + const + [ "\nEND." ]

def choiceWithWeights(elemFreqTuples):
  """Like choice but takes into account weights."""
  X = random()*sum([f for (i,f) in elemFreqTuples])
  s = 0.
  for (i,f) in elemFreqTuples:
    s += f
    if X < s: break
  return i


if __name__ == '__main__':
  instance = TimetablingInstance.from_argv()
  inst_lns = instance.genInstanceDef()
  (opts, args) = parser.parse_args()
  file = open(opts.out, "w")
  for line in inst_lns:
    file.write(line)
  file.close()
